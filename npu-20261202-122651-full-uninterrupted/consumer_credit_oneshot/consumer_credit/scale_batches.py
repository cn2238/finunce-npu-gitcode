"""Bounded preparation and ledger replay around the existing MAS batch runner.

One shard contains at most 1,000 households. The existing MAS converter and
runner own inference; this module never calls a model or starts a service.
Completed choices, paired results and compact outcomes are saved as validated
gzip JSONL. Full monthly ledgers are retained only when explicitly requested.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import errno
import gzip
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from .adapters import ContractError, strict_json_loads
from .mas_bridge import export_prepared_inputs, import_mas_results
from .pipeline import load_json, prepare_experiment, read_jsonl, run_experiment, write_json

MAX_HOUSEHOLDS = 1000
MANAGED_KIND = "consumer_credit_bounded_shard_v1"
# /SharePath is a distributed DTFS mount. During parallel shard finalization,
# rmtree() can finish unlinking entries before the mount's directory metadata
# has converged for the final rmdir(). Retry only filesystem-transient errors;
# data validation and ordinary I/O errors must still fail the shard.
_CLEANUP_RETRY_ERRNOS = frozenset((errno.ENOTEMPTY, errno.ESTALE, errno.EBUSY))
_CLEANUP_RETRY_DELAYS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    write_json(temporary, value)
    os.replace(temporary, path)


def _json_rows(path: Path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            row = strict_json_loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{number}: expected an object")
            yield row


def _save_validated_gzip(source: Path, destination: Path, *, omit=(), verify=True) -> dict:
    """Write, decompress and compare every parsed record before any cleanup."""
    temporary = destination.with_name(destination.name + ".tmp")
    count = 0
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as handle:
        for row in _json_rows(source):
            row = {key: value for key, value in row.items() if key not in omit}
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            count += 1
    if verify:
        # The temporary suffix is deliberately not .gz, so use gzip explicitly.
        with gzip.open(temporary, "rt", encoding="utf-8") as compressed:
            verified = 0
            for original, encoded in zip_longest(_json_rows(source), compressed):
                if original is None or encoded is None:
                    raise ValueError("Compressed record count differs from the generated source")
                wanted = {key: value for key, value in original.items() if key not in omit}
                if strict_json_loads(encoded) != wanted:
                    raise ValueError("Compressed record content differs from the generated source")
                verified += 1
        if verified != count:
            raise ValueError("Compressed row validation failed")
    os.replace(temporary, destination)
    return {"rows": count, "bytes": destination.stat().st_size,
            "compression_complete": True, "decompressed_records_verified": bool(verify)}


def _save_rows_gzip(rows, destination: Path, *, verify=True) -> dict:
    source = destination.with_name(destination.name + ".source.jsonl")
    with source.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    result = _save_validated_gzip(source, destination, verify=verify)
    source.unlink()  # only this function's generated temporary file
    return result


def _remove_generated_directory(directory: Path, shard: Path) -> None:
    resolved, root = directory.resolve(), shard.resolve()
    if directory.is_symlink() or resolved.parent != root or directory.name not in {"prepared", "native", "imported", "replayed", "converted"}:
        raise ValueError("Cleanup target is not this shard's generated directory")
    for attempt in range(len(_CLEANUP_RETRY_DELAYS) + 1):
        if not directory.exists():
            return
        if directory.is_symlink():
            raise ValueError("Generated cleanup target became a symlink")
        if any(path.is_symlink() for path in directory.rglob("*")):
            raise ValueError("Generated cleanup directory contains a symlink")
        try:
            shutil.rmtree(directory)
            return
        except FileNotFoundError:
            # Another cleanup attempt or the filesystem's delayed directory
            # update removed it between the existence check and rmtree().
            return
        except OSError as error:
            if error.errno not in _CLEANUP_RETRY_ERRNOS or attempt == len(_CLEANUP_RETRY_DELAYS):
                raise
            time.sleep(_CLEANUP_RETRY_DELAYS[attempt])


def _cleanup_generated_shard(shard: Path, descriptor: dict) -> None:
    if not (descriptor.get("archive_validation_passed") or descriptor.get("archive_storage_complete")):
        raise ValueError("Generated shard cleanup requires completed permanent archives")
    for name in ("prepared", "native", "imported", "replayed"):
        _remove_generated_directory(shard / name, shard)
    task_root = Path(descriptor["tasks_directory"]).resolve()
    for filename in descriptor["task_files"]:
        target = task_root / filename
        if Path(filename).name != filename or not filename.startswith(shard.name + "_") or target.is_symlink() or target.resolve().parent != task_root:
            raise ValueError("Task cleanup target is not this shard's generated task")
        target.unlink(missing_ok=True)


def prepare_batch(households: list[dict], shard_dir: str | Path, tasks_dir: str | Path,
                  model_alias: str, persona_metadata: dict, *, mas_root: str | Path,
                  mas_python: str, batch_size: int = 1000, config: dict | None = None,
                  seed: int = 20261012) -> dict:
    """Create one bounded household shard and publish existing-converter tasks."""
    shard, tasks = Path(shard_dir).resolve(), Path(tasks_dir).resolve()
    if not 1 <= len(households) <= MAX_HOUSEHOLDS:
        raise ValueError("A shard must contain 1..1000 complete households")
    if batch_size < 2 or batch_size % 2:
        raise ValueError("MAS batch_size must be a positive even number to retain paired conditions")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", shard.name):
        raise ValueError("Use a short readable shard directory name, e.g. cc000001")
    if shard.exists():
        raise ValueError("Use a new shard directory; completed shards must not be overwritten")
    shard.mkdir(parents=True)
    descriptor = {"kind": MANAGED_KIND, "state": "preparing", "shard_name": shard.name,
                  "households": len(households), "model_alias": model_alias,
                  "persona_revision": persona_metadata["revision"], "tasks_directory": str(tasks),
                  "task_files": [], "seed": seed}
    _atomic_json(shard / "batch.json", descriptor)
    prepared = prepare_experiment(shard / "prepared", households=households, config=config,
                                  persona_metadata=persona_metadata, seed=seed)
    preflight = prepared["manifest"]["preflight"]
    if not preflight["passed"] or preflight["accepted_scenarios"] != 2 * len(households):
        raise ValueError("The main shard must contain exactly two valid conditions per household")
    exported = export_prepared_inputs(shard / "prepared", shard / "native", model=model_alias)
    if exported["errors"] or exported["manifest"]["exported_requests"] != 2 * len(households):
        raise ValueError("All household conditions must be supported by the MAS export")
    command = [mas_python, "-m", "examples.persona_choice.convert_laya_inputs",
               str(shard / "native" / "laya_inputs.jsonl"), "--model", model_alias,
               "--batch-size", str(batch_size), "--out-dir", str(shard / "converted"),
               "--prefix", shard.name]
    subprocess.run(command, cwd=str(Path(mas_root).resolve()), check=True)
    converted = sorted((shard / "converted").glob("*.jsonl"))
    ids, task_rows = set(), 0
    for path in converted:
        rows = read_jsonl(path)
        if len(rows) % 2:
            raise ValueError("Existing converter split a household condition pair")
        for first, second in zip(rows[::2], rows[1::2]):
            a, b = first["meta"]["scenario_id"], second["meta"]["scenario_id"]
            if a.rsplit(".", 1)[0] != b.rsplit(".", 1)[0] or not a.endswith(".baseline") or not b.endswith(".intervention"):
                raise ValueError("MAS task file must retain adjacent baseline/intervention household pairs")
        for row in rows:
            if row["agent_id"] in ids:
                raise ValueError("Duplicate MAS task agent ID")
            ids.add(row["agent_id"])
        task_rows += len(rows)
    if task_rows != 2 * len(households):
        raise ValueError("MAS converter task count differs from the prepared condition count")
    tasks.mkdir(parents=True, exist_ok=True)
    if any((tasks / path.name).exists() for path in converted):
        raise ValueError("Task file name already exists; use a distinct shard name")
    descriptor.update(state="publishing", logical_decisions=task_rows, task_files=[path.name for path in converted])
    # Save the allowed external cleanup names before publishing any tasks.
    _atomic_json(shard / "batch.json", descriptor)
    for path in converted:
        temporary = tasks / (path.name + ".publishing")
        shutil.copyfile(path, temporary)
        os.replace(temporary, tasks / path.name)
    _remove_generated_directory(shard / "converted", shard)
    descriptor["state"] = "prepared"
    _atomic_json(shard / "batch.json", descriptor)
    return descriptor


def finalize_batch(shard_dir: str | Path, results_paths: list[str | Path], model_metadata: dict,
                   *, keep_monthly_ledger: bool = False, cleanup: bool = True,
                   verify_compression: bool = True) -> dict:
    """Replay all ledgers, retain compact verified artifacts and sufficient stats.

    Runner errors/missing results are retained in coverage and pair exclusions;
    they are never silently selected or imputed. Cleanup only touches generated
    shard intermediates and the descriptor's own converted task files. External
    runner result files are never deleted by this module.
    """
    shard = Path(shard_dir).resolve()
    descriptor = load_json(shard / "batch.json")
    if descriptor.get("kind") != MANAGED_KIND or descriptor.get("shard_name") != shard.name:
        raise ValueError("Not a managed bounded consumer-credit shard")
    if descriptor.get("state") == "finalized":
        summary = load_json(shard / "summary.json")
        if cleanup:
            # A restart can reach this branch after the completed marker was
            # written but before cleanup. Recheck retained record readability
            # and coverage, then finish the same bounded cleanup idempotently.
            if verify_compression:
                for name, archive in summary["archives"].items():
                    path = shard / (name + ".jsonl.gz")
                    if sum(1 for _ in _json_rows(path)) != archive["rows"]:
                        raise ValueError("Finalized shard archive record coverage changed")
                descriptor["archive_validation_passed"] = True
                _atomic_json(shard / "batch.json", descriptor)
            _cleanup_generated_shard(shard, descriptor)
        return summary
    if descriptor.get("state") != "prepared":
        raise ValueError("Shard is not ready for result import")
    # A previous interrupted post-processing attempt has only generated these
    # two directories. Rebuilding them leaves original persona/results intact.
    for name in ("imported", "replayed"):
        _remove_generated_directory(shard / name, shard)
    imported = import_mas_results(shard / "prepared", shard / "native", results_paths,
                                  shard / "imported", model_metadata=model_metadata)
    replayed = run_experiment(shard / "prepared", shard / "replayed",
                             predictions_path=shard / "imported" / "predictions.jsonl",
                             model_metadata=model_metadata)
    report = replayed["report"]
    archive = {}
    archive["predictions"] = _save_validated_gzip(shard / "imported" / "predictions.jsonl", shard / "predictions.jsonl.gz", verify=verify_compression)
    archive["choices"] = _save_validated_gzip(shard / "replayed" / "choices.jsonl", shard / "choices.jsonl.gz", verify=verify_compression)
    archive["outcomes"] = _save_validated_gzip(shard / "replayed" / "results.jsonl", shard / "outcomes.jsonl.gz", omit=("monthly_ledger",), verify=verify_compression)
    archive["pairs"] = _save_rows_gzip(report["paired"]["pairs"], shard / "pairs.jsonl.gz", verify=verify_compression)
    archive["errors"] = _save_rows_gzip(imported["errors"] + replayed["errors"], shard / "errors.jsonl.gz", verify=verify_compression)
    if keep_monthly_ledger:
        archive["monthly_ledger"] = _save_validated_gzip(shard / "replayed" / "monthly_ledger.jsonl", shard / "monthly_ledger.jsonl.gz", verify=verify_compression)
    choices, usage_counts, actual_models = defaultdict(Counter), Counter(), Counter()
    for row in imported["predictions"]:
        result = row.get("engine_result") or {}
        usage = result.get("usage") or {}
        if isinstance(usage, dict):
            usage_counts["truncated_inputs"] += bool(usage.get("truncated"))
            usage_counts["state_tokens_dropped"] += int(usage.get("state_tokens_dropped") or 0)
            # Count retained valid encoder inputs, excluding failed/retry work.
            if row.get("bridge_status") == "valid":
                usage_counts["input_tokens"] += int(usage.get("input_tokens") or 0)
                usage_counts["output_tokens"] += int(usage.get("output_tokens") or 0)
        actual_models[str(result.get("model", "missing"))] += 1
    for row in replayed["choices"]:
        variant = row["scenario_id"].rsplit(".", 1)[-1]
        choices[variant][row["action"]["choice"] if row.get("action") else "invalid"] += 1
    outcomes = replayed["results"]
    summary = {"kind": MANAGED_KIND, "shard_name": shard.name, "households": descriptor["households"],
               "logical_decisions": descriptor["logical_decisions"], "model_metadata": model_metadata,
               "import_coverage": imported["manifest"]["coverage"],
               "prediction_coverage": report["prediction_coverage"],
               "expected_pairs": report["paired"]["expected_pairs"], "complete_pairs": report["paired"]["complete_pairs"],
               "excluded_pairs": report["paired"]["excluded_pairs"],
               "paired_aggregates": [{key: value for key, value in item.items() if key != "theory"} for item in report["paired"]["aggregates"]],
               "outcome_aggregates": report["outcome_aggregates"],
               "choice_counts": {key: dict(value) for key, value in choices.items()},
               "engine_usage_counts": dict(usage_counts), "actual_model_counts": dict(actual_models),
               "completed_accounting_results": sum(row.get("accounting_checks_passed") is True for row in outcomes),
               "accounting_failed_results": sum(row.get("status") == "completed" and row.get("accounting_checks_passed") is not True for row in outcomes),
               "error_code_counts": dict(Counter(row.get("code", "unknown") for row in imported["errors"] + replayed["errors"])),
               "has_errors": bool(imported["errors"] or replayed["errors"]), "archives": archive,
               "monthly_ledger_retained": keep_monthly_ledger,
               "interpretation": "Controlled financial simulation outcomes; not observed real household contracts or population default predictions."}
    _atomic_json(shard / "summary.json", summary)
    descriptor.update(state="finalized", monthly_ledger_retained=keep_monthly_ledger,
                      archive_validation_passed=all(item["decompressed_records_verified"] for item in archive.values()),
                      archive_storage_complete=all(item["compression_complete"] for item in archive.values()),
                      archive_validation_policy="decompressed_record_comparison" if verify_compression else "compression_complete_and_written_record_count")
    _atomic_json(shard / "batch.json", descriptor)
    if cleanup:
        _cleanup_generated_shard(shard, descriptor)
    return summary


def aggregate_batches(shard_dirs, output: str | Path) -> dict:
    """Combine per-shard sufficient statistics without loading all households."""
    totals, errors, usage, actual_models = Counter(), Counter(), Counter(), Counter()
    choices, paired, outcome_groups = defaultdict(Counter), {}, {}
    names, metadata = set(), None
    for directory in shard_dirs:
        item = load_json(Path(directory) / "summary.json")
        if item["shard_name"] in names:
            raise ValueError("Duplicate finalized shard would double-count households")
        names.add(item["shard_name"])
        if metadata is None:
            metadata = item["model_metadata"]
        elif metadata != item["model_metadata"]:
            raise ValueError("Do not combine different model/persona/renderer settings")
        for field in ("households", "logical_decisions", "expected_pairs", "complete_pairs", "excluded_pairs", "completed_accounting_results", "accounting_failed_results"):
            totals[field] += item[field]
        for field in ("expected_scenarios", "valid_choices", "invalid_choices", "raw_prediction_lines", "actual_prediction_calls", "monthly_model_calls", "error_count"):
            totals[field] += item["prediction_coverage"].get(field, 0)
        errors.update(item["error_code_counts"])
        usage.update(item["engine_usage_counts"])
        actual_models.update(item["actual_model_counts"])
        for variant, counts in item["choice_counts"].items():
            choices[variant].update(counts)
        for group in item["outcome_aggregates"]:
            key = tuple(group[field] for field in ("pair_family", "variant", "evaluation_split", "weight_kind", "prediction_kind"))
            current = outcome_groups.setdefault(key, {field: group[field] for field in ("pair_family", "variant", "evaluation_split", "weight_kind", "prediction_kind")})
            current.setdefault("n", 0)
            current.setdefault("weight_sum", 0)
            current.setdefault("cash_exhaustion_event_count", 0)
            current.setdefault("cash_exhaustion_weighted_sum", 0)
            current.setdefault("weighted_metric_sums", Counter())
            current["n"] += group["n"]
            current["weight_sum"] += group["weight_sum"]
            current["cash_exhaustion_event_count"] += group["cash_exhaustion_event_count"]
            current["cash_exhaustion_weighted_sum"] += group["weighted_cash_exhaustion_share"] * group["weight_sum"]
            for metric, mean in group["weighted_mean"].items():
                current["weighted_metric_sums"][metric] += mean * group["weight_sum"]
        for group in item["paired_aggregates"]:
            key = (group["pair_family"], group["evaluation_split"], group["weight_kind"])
            current = paired.setdefault(key, {"pair_family": key[0], "evaluation_split": key[1], "weight_kind": key[2],
                                              "counts": Counter(), "metrics": defaultdict(Counter)})
            for field in ("expected_pair_count", "complete_pair_count", "excluded_pair_count", "expected_weight_sum", "eligible_weight_sum", "weights_with_unknown_denominator_count"):
                current["counts"][field] += group[field]
            for metric, coverage in group["metric_coverage"].items():
                values = current["metrics"][metric]
                values["eligible_pair_count"] += coverage["eligible_pair_count"]
                values["eligible_weight_sum"] += coverage["eligible_weight_sum"]
                values["unavailable_pair_count"] += coverage["unavailable_pair_count"]
                values["weighted_sum"] += group["weighted_sum_deltas"].get(metric) or 0
                values["unweighted_sum"] += (group["unweighted_mean_deltas"].get(metric) or 0) * coverage["eligible_pair_count"]
    aggregates = []
    for current in paired.values():
        counts = dict(current.pop("counts"))
        metric_values = current.pop("metrics")
        current.update(counts, weighted_mean_deltas={}, unweighted_mean_deltas={}, weighted_sum_deltas={}, metric_coverage={})
        current["pair_coverage"] = counts["complete_pair_count"] / counts["expected_pair_count"] if counts["expected_pair_count"] else None
        for metric, values in metric_values.items():
            current["weighted_sum_deltas"][metric] = values["weighted_sum"]
            current["weighted_mean_deltas"][metric] = values["weighted_sum"] / values["eligible_weight_sum"] if values["eligible_weight_sum"] else None
            current["unweighted_mean_deltas"][metric] = values["unweighted_sum"] / values["eligible_pair_count"] if values["eligible_pair_count"] else None
            current["metric_coverage"][metric] = {key: values[key] for key in ("eligible_pair_count", "eligible_weight_sum", "unavailable_pair_count")}
        aggregates.append(current)
    outcome_aggregates = []
    for current in outcome_groups.values():
        denominator = current["weight_sum"]
        current["weighted_mean"] = {metric: value / denominator for metric, value in current.pop("weighted_metric_sums").items()} if denominator else {}
        current["weighted_cash_exhaustion_share"] = current.pop("cash_exhaustion_weighted_sum") / denominator if denominator else None
        outcome_aggregates.append(current)
    result = {"kind": "consumer_credit_bounded_aggregate_v1", "completed_shards": len(names), **dict(totals),
              "model_metadata": metadata, "paired_aggregates": aggregates, "outcome_aggregates": outcome_aggregates,
              "choice_counts": {key: dict(value) for key, value in choices.items()},
              "error_code_counts": dict(errors), "engine_usage_counts": dict(usage), "actual_model_counts": dict(actual_models),
              "population_effect_identified": False, "monetary_unit": "CNY cents"}
    _atomic_json(Path(output), result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--households", type=Path, required=True, help="One bounded exact-household JSONL shard, at most 1000 rows")
    prepare.add_argument("--shard-dir", type=Path, required=True)
    prepare.add_argument("--tasks-dir", type=Path, required=True)
    prepare.add_argument("--model", required=True)
    prepare.add_argument("--persona-metadata", type=Path, required=True)
    prepare.add_argument("--mas-root", type=Path, required=True)
    prepare.add_argument("--mas-python", required=True)
    prepare.add_argument("--batch-size", type=int, default=1000)
    prepare.add_argument("--config", type=Path)
    prepare.add_argument("--seed", type=int, default=20261012)
    finalize = commands.add_parser("finalize")
    finalize.add_argument("--shard-dir", type=Path, required=True)
    finalize.add_argument("--results", nargs="+", type=Path, required=True)
    finalize.add_argument("--model-metadata", type=Path, required=True)
    finalize.add_argument("--keep-monthly-ledger", action="store_true")
    finalize.add_argument("--keep-intermediates", action="store_true")
    aggregate = commands.add_parser("aggregate")
    aggregate.add_argument("--shards-root", type=Path, required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            # Stop at row 1001; a mistakenly supplied full panel is not loaded.
            households = []
            for row in _json_rows(args.households):
                households.append(row)
                if len(households) > MAX_HOUSEHOLDS:
                    raise ValueError("Input file exceeds the 1000-household bounded shard limit")
            result = prepare_batch(households, args.shard_dir, args.tasks_dir, args.model,
                                   load_json(args.persona_metadata), mas_root=args.mas_root,
                                   mas_python=args.mas_python, batch_size=args.batch_size,
                                   config=load_json(args.config) if args.config else None, seed=args.seed)
        elif args.command == "finalize":
            result = finalize_batch(args.shard_dir, args.results, load_json(args.model_metadata),
                                    keep_monthly_ledger=args.keep_monthly_ledger, cleanup=not args.keep_intermediates)
        else:
            shards = [path.parent for path in sorted(args.shards_root.glob("*/summary.json"))]
            result = aggregate_batches(shards, args.output)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 2 if result.get("has_errors") else 0
    except (ContractError, OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"command": args.command, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
