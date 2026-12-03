"""Local format bridge to MAS's existing persona_choice converter/runner.

The reference format is perf/mas-opt-20261012. This module exports one bounded
prepared batch and imports results; it never loads a model or calls a service.
MAS owns its internal protocol. Experiment acceptance uses normal IDs, option
order and typed choices, without a source or content fingerprint requirement.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from .adapters import ContractError, parse_prediction, strict_json_loads, validate_model_metadata
from .pipeline import _new_output, _timestamp, load_json, load_prepared, read_jsonl, write_json, write_jsonl

MAS_REVISION = "perf/mas-opt-20261012"


def _strip_internal_keys(value):
    """Omit vendor/internal fingerprint fields from local experiment records.

    Match key words, including camelCase, without treating e.g. share as SHA.
    Normal identifiers, version names and result values are retained.
    """
    if isinstance(value, dict):
        cleaned = {}
        for key, child in value.items():
            words = re.split(r"[^a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key)).lower())
            if any(word in {"hash", "hashes", "digest", "digests", "fingerprint", "fingerprints", "checksum", "checksums"}
                   or re.fullmatch(r"sha\d*|md5", word) for word in words):
                continue
            cleaned[key] = _strip_internal_keys(child)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_strip_internal_keys(child) for child in value]
    return value


def grouped_task_id(pair_family: str, variant: str, option_ids: list[str]) -> str:
    """A readable grouping ID; order does not change the option-ID set."""
    parts = [quote(pair_family, safe=""), quote(variant, safe=""), "action",
             ",".join(quote(option_id, safe="") for option_id in sorted(option_ids))]
    return "cc:" + ":".join(parts)


def _validate_model_alias(model: str | None) -> None:
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ContractError("invalid_mas_model_alias", "The optional existing-engine model alias must be nonempty.")


def _request_record(scenario: dict, request: dict, model: str | None) -> dict:
    option_order = list(request["questions"]["action"]["criteria"])
    return {"scenario_id": scenario["scenario_id"],
            "task_id": grouped_task_id(scenario["pair_family"], scenario["variant"], option_order),
            "option_order": option_order, "pair_family": scenario["pair_family"], "variant": scenario["variant"],
            "expected_agent_id": scenario["scenario_id"] + (f"-{model}" if model else ""),
            "export_status": "exported" if len(option_order) >= 2 else "quarantined"}


def export_prepared_inputs(prepared: str | Path, output: str | Path, *, model: str | None = None) -> dict:
    """Export original state/questions and ID-only meta for MAS's converter.

    Single-option requests are explicit quarantines: the existing MAS plugin
    requires at least two criteria. Never duplicate options to satisfy that rule.
    """
    _validate_model_alias(model)
    prepared_manifest, scenarios, requests = load_prepared(prepared)
    directory = _new_output(output, ("manifest.json", "laya_inputs.jsonl", "request_index.jsonl"))
    inputs, request_index, errors, quarantine, task_sets = [], [], [], [], {}
    for scenario in scenarios:
        scenario_id = scenario["scenario_id"]
        if scenario_id not in requests:
            errors.append({"code": "prepared_scenario_quarantined", "scenario_id": scenario_id,
                           "message": "No eligible request exists; the preparation quarantine remains authoritative."})
            continue
        request = requests[scenario_id]
        record = _request_record(scenario, request, model)
        request_index.append(record)
        if record["export_status"] != "exported":
            error = {"code": "mas_requires_two_options", "scenario_id": scenario_id,
                     "message": "MAS native plugin requires at least two criteria; this scene remains an explicit unsupported-format quarantine."}
            errors.append(error)
            quarantine.append({"request": record, "model_input": {"state": request["state"], "questions": request["questions"]}, "error": error})
            continue
        criteria_set = sorted(record["option_order"])
        if record["task_id"] in task_sets and task_sets[record["task_id"]] != criteria_set:
            raise ContractError("mas_task_group_collision", "A task_id cannot carry different option-ID sets.")
        task_sets[record["task_id"]] = criteria_set
        action = request["questions"]["action"]
        if set(action) != {"type", "instructions", "criteria"}:
            raise ContractError("mas_native_question_keys", "Native MAS questions require exactly type, instructions and criteria.")
        meta = {key: record[key] for key in ("scenario_id", "task_id", "option_order", "pair_family", "variant")}
        if model:
            meta["arm"] = model
        inputs.append({"state": copy.deepcopy(request["state"]), "questions": copy.deepcopy(request["questions"]), "meta": meta})
    write_jsonl(directory / "laya_inputs.jsonl", inputs)
    write_jsonl(directory / "request_index.jsonl", request_index)
    write_jsonl(directory / "quarantine.jsonl", quarantine)
    write_jsonl(directory / "errors.jsonl", errors)
    manifest = {"schema_version": "consumer_credit_oneshot_v1", "stage": "mas_native_format_export", "created_utc": _timestamp(),
                "mas_revision": MAS_REVISION, "prepared_directory": str(Path(prepared).resolve()),
                "persona_revision": prepared_manifest["persona_metadata"]["revision"], "model_alias": model,
                "prepared_scenarios": len(scenarios), "indexed_requests": len(request_index), "exported_requests": len(inputs),
                "quarantined_requests": len(quarantine), "error_count": len(errors), "task_groups": task_sets,
                "pending_checks": ["actual_converter_AgentId_type_validation", "World_protobuf_perception_7KiB_limit", "Brain_DTO_8KiB_limit", "model_renderer_and_checkpoint", "live_server_deployment"],
                "real_service_called": False, "formal_2m_execution_benchmarked": False,
                "scope": "One bounded prepared batch. Existing MAS converter uses a list internally; pre-shard a complete delivery before using it."}
    write_json(directory / "manifest.json", manifest)
    return {"output": str(directory), "manifest": manifest, "errors": errors, "request_index": request_index}


def _load_export(prepared: str | Path, exported: str | Path) -> tuple[dict, dict, dict]:
    prepared_manifest, scenarios, requests = load_prepared(prepared)
    directory = Path(exported).resolve()
    export_manifest = _strip_internal_keys(load_json(directory / "manifest.json"))
    if export_manifest.get("stage") != "mas_native_format_export":
        raise ContractError("unsupported_mas_export", "Expected a native export manifest from this bridge.")
    model = export_manifest.get("model_alias")
    _validate_model_alias(model)
    request_index = {}
    scenario_by_id = {scenario["scenario_id"]: scenario for scenario in scenarios}
    for record in read_jsonl(directory / "request_index.jsonl"):
        if not isinstance(record, dict) or not isinstance(record.get("scenario_id"), str):
            raise ContractError("invalid_mas_request_index", "Each native request index row requires a scenario ID.")
        scenario_id = record["scenario_id"]
        if scenario_id in request_index or scenario_id not in requests or scenario_id not in scenario_by_id:
            raise ContractError("invalid_mas_request_index", "The native request index has duplicate or unknown scenario IDs.")
        expected = _request_record(scenario_by_id[scenario_id], requests[scenario_id], model)
        for field, value in expected.items():
            if record.get(field) != value:
                raise ContractError("mas_request_index_mismatch", "Native request IDs, option order or format status disagree with preparation.", scenario_id=scenario_id, field=field)
        request_index[scenario_id] = expected
    if set(request_index) != set(requests):
        raise ContractError("mas_request_index_coverage_mismatch", "Every eligible request requires one native index row or explicit quarantine.")
    return prepared_manifest, requests, {"manifest": export_manifest, "request_index": request_index}


def _verify_result(row: dict, record: dict, model: str | None, metadata: dict) -> dict:
    for field, expected in (("meta_scenario_id", record["scenario_id"]), ("agent_id", record["expected_agent_id"]),
                            ("meta_task_id", record["task_id"]), ("meta_option_order", record["option_order"])):
        if row.get(field) != expected:
            raise ContractError("mas_result_identity_mismatch", "MAS result IDs or option order disagree with the exported request.", field=field)
    if record["export_status"] != "exported":
        raise ContractError("mas_scenario_not_exported", "This request was quarantined by the native two-option rule.")
    if model and row.get("meta_arm") != model:
        raise ContractError("mas_model_arm_mismatch", "MAS meta_arm differs from the export model alias.")
    status = row.get("status")
    if status in {"error", "missing"}:
        raise ContractError("mas_engine_" + status, "The engine reported " + status + "; no fallback action is assigned.", engine_error=row.get("error"))
    if status != "ok":
        raise ContractError("mas_unknown_result_status", "MAS status must be ok, error or missing.")
    if row.get("task_id") != record["task_id"]:
        raise ContractError("mas_committed_task_mismatch", "Committed task_id differs from the exported request.")
    if model and row.get("requested_model") != model:
        raise ContractError("mas_requested_model_mismatch", "MAS requested_model differs from the export alias.")
    if row.get("provider") == "fake" and metadata["model_kind"] != "explicit_stub":
        raise ContractError("mas_fake_provider_mislabelled", "Fake provider results require explicit_stub metadata.")
    if "options" in row:
        options = row["options"]
        if not isinstance(options, list) or any(not isinstance(option, dict) for option in options) or [option.get("id") for option in options] != record["option_order"]:
            raise ContractError("mas_result_option_order_mismatch", "Returned option IDs must preserve the presented order.")
    # Keep the experiment's complete-key/range/unit-mass contract. Never add
    # missing probabilities, renormalize a result or substitute a chosen option.
    prediction = {"action": {"choice": row.get("option_id"), "probabilities": row.get("probabilities")}}
    parse_prediction(prediction, record["option_order"])
    return prediction


def import_mas_results(prepared: str | Path, exported: str | Path, results_paths: str | Path | list,
                       output: str | Path, *, model_metadata: dict) -> dict:
    """Import MAS's final choices with explicit errors and ID coverage.

    Raw response text is never interpreted as a choice. Vendor protocol fields
    are ignored and removed recursively before local results/receipts are saved.
    Malformed lines retain their location and error without copying opaque input.
    """
    prepared_manifest, requests, export = _load_export(prepared, exported)
    metadata = _strip_internal_keys(copy.deepcopy(model_metadata))
    validate_model_metadata(metadata, external=True)
    if metadata["persona_revision"] != prepared_manifest["persona_metadata"]["revision"]:
        raise ContractError("persona_revision_mismatch", "Engine run metadata and prepared persona revision disagree.")
    directory = _new_output(output, ("manifest.json", "predictions.jsonl", "receipts.jsonl", "raw"))
    paths = [Path(results_paths)] if isinstance(results_paths, (str, Path)) else [Path(path) for path in results_paths]
    request_index, model = export["request_index"], export["manifest"].get("model_alias")
    agent_to_scenario = {record["expected_agent_id"]: scenario_id for scenario_id, record in request_index.items()}
    entries, errors, receipts, by_scenario = [], [], [], defaultdict(list)
    raw_directory = directory / "raw"
    raw_directory.mkdir()
    for source_index, path in enumerate(paths):
        raw_rows = []
        with path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                receipt = {"source_index": source_index, "source_name": path.name, "line_number": line_number}
                scenario_id = f"unbound_mas_row_{source_index}_{line_number}"
                row = None
                try:
                    row = _strip_internal_keys(strict_json_loads(line))
                    if not isinstance(row, dict):
                        raise ContractError("mas_result_not_object", "Every MAS result line must be an object.")
                    claimed_id, agent_id = row.get("meta_scenario_id"), row.get("agent_id")
                    # Agent identity associates an invalid row with its intended
                    # denominator. It never rescues an incorrect/missing meta ID.
                    if isinstance(agent_id, str) and agent_id in agent_to_scenario:
                        scenario_id = agent_to_scenario[agent_id]
                    elif isinstance(claimed_id, str) and claimed_id:
                        scenario_id = claimed_id
                    if scenario_id not in request_index:
                        raise ContractError("mas_unknown_scenario", "MAS result refers to no prepared scenario.")
                    record = request_index[scenario_id]
                    prediction = _verify_result(row, record, model, metadata)
                    entry = {"scenario_id": scenario_id, "prediction": prediction, "prediction_kind": metadata["model_kind"],
                             "option_order": record["option_order"], "bridge_status": "valid", "engine_result": row}
                    receipt["status"] = "valid"
                except (ContractError, ValueError, TypeError) as exc:
                    error = exc.as_dict() if isinstance(exc, ContractError) else {"code": "invalid_mas_result_json", "message": "MAS result is blank, malformed, duplicate-keyed or non-finite JSON."}
                    error = {"source_index": source_index, "line_number": line_number, "scenario_id": scenario_id, **error}
                    errors.append(error)
                    record = request_index.get(scenario_id)
                    entry = {"scenario_id": scenario_id, "prediction_error": error, "prediction_kind": metadata["model_kind"],
                             "bridge_status": "invalid", "engine_result": row}
                    if record:
                        entry["option_order"] = record["option_order"]
                    receipt.update(status="invalid", error=error)
                receipt.update(assigned_scenario_id=scenario_id, result=row)
                raw_rows.append(row if row is not None else {"status": "invalid_json", "line_number": line_number, "error": receipt["error"]})
                entries.append(entry)
                receipts.append(receipt)
                by_scenario[scenario_id].append(entry)
        write_jsonl(raw_directory / f"{source_index:04d}_{path.name}", raw_rows)
    for scenario_id, rows in by_scenario.items():
        if len(rows) > 1:
            error = {"code": "mas_duplicate_scenario_result", "scenario_id": scenario_id, "count": len(rows),
                     "message": "All duplicate logical results are invalidated. The runner must supply one final result; no first/last row wins."}
            errors.append(error)
            for row in rows:
                row.pop("prediction", None)
                row.update(prediction_error=error, bridge_status="invalid")
            for receipt in receipts:
                if receipt["assigned_scenario_id"] == scenario_id:
                    receipt.update(status="invalid", error=error)
    for scenario_id, record in request_index.items():
        if scenario_id not in by_scenario:
            error = {"code": "mas_missing_result" if record["export_status"] == "exported" else "mas_scenario_not_exported", "scenario_id": scenario_id,
                     "message": "No final MAS result was supplied; the scenario remains an explicit invalid denominator without a fallback."}
            errors.append(error)
            entries.append({"scenario_id": scenario_id, "prediction_error": error, "prediction_kind": metadata["model_kind"],
                            "option_order": record["option_order"], "bridge_status": "invalid"})
    valid_scenarios = {row["scenario_id"] for row in entries if row["bridge_status"] == "valid" and row["scenario_id"] in request_index}
    write_jsonl(directory / "predictions.jsonl", entries)
    write_jsonl(directory / "receipts.jsonl", receipts)
    write_jsonl(directory / "errors.jsonl", errors)
    write_json(directory / "model_metadata.json", metadata)
    coverage = {"expected_prepared_requests": len(request_index),
                "exported_requests": sum(record["export_status"] == "exported" for record in request_index.values()),
                "raw_result_lines": len(receipts), "valid_scenario_choices": len(valid_scenarios),
                "invalid_or_missing_scenarios": len(request_index) - len(valid_scenarios),
                "error_count": len(errors), "error_code_counts": dict(Counter(error["code"] for error in errors))}
    manifest = {"schema_version": "consumer_credit_oneshot_v1", "stage": "mas_results_local_import", "created_utc": _timestamp(),
                "mas_revision": MAS_REVISION, "prepared_directory": str(Path(prepared).resolve()),
                "native_export_directory": str(Path(exported).resolve()), "model_metadata": metadata,
                "coverage": coverage, "real_service_called_by_bridge": False, "formal_2m_execution_benchmarked": False,
                "probability_policy": "Strict complete option-ID/range/unit-mass validation. No normalization, filled probability, substituted option or resampled choice."}
    write_json(directory / "manifest.json", manifest)
    return {"output": str(directory), "manifest": manifest, "errors": errors, "predictions": entries}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local export/import formats for the existing MAS persona_choice engine; no service calls.")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--prepared", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--model", help="Actual existing-engine model alias; use the same alias with MAS convert_laya_inputs --model.")
    importer = commands.add_parser("import")
    importer.add_argument("--prepared", type=Path, required=True)
    importer.add_argument("--exported", type=Path, required=True)
    importer.add_argument("--results", type=Path, nargs="+", required=True)
    importer.add_argument("--model-metadata", type=Path, required=True)
    importer.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = export_prepared_inputs(args.prepared, args.output, model=args.model)
            summary = {"command": "export", "output": result["output"], **{key: result["manifest"][key] for key in ("indexed_requests", "exported_requests", "quarantined_requests", "error_count")}}
        else:
            result = import_mas_results(args.prepared, args.exported, args.results, args.output, model_metadata=load_json(args.model_metadata))
            summary = {"command": "import", "output": result["output"], **result["manifest"]["coverage"]}
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if not result["errors"] else 2
    except (ContractError, OSError, ValueError, TypeError, KeyError) as exc:
        error = exc.as_dict() if isinstance(exc, ContractError) else {"code": "mas_bridge_failed", "message": type(exc).__name__ + ": " + str(exc)}
        print(json.dumps({"command": args.command, "error": error}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

