"""Reproducible offline preparation, one-shot execution and external JSONL replay."""
from __future__ import annotations

import copy
import json
import platform
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .adapters import (
    RENDERER_REFERENCE, SCHEMA_VERSION, ContractError,
    PythonCallableAdapter, RuleBaselineAdapter, baseline_metadata, evaluation_split,
    parse_prediction, private_group, strict_json_loads,
    validate_group_splits, validate_household, validate_model_metadata, validate_persona_for_real_model, validate_scenario,
)
from .evaluation import evaluate_results

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED = 20261012


def _experiment_fields(value):
    """Ignore legacy engine or experiment integrity fields in new outputs."""
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            words = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key)).lower().replace("-", "_").split("_")
            if any(word in {"hash", "hashes", "fingerprint", "fingerprints", "digest", "digests", "checksum", "md5"}
                   or re.fullmatch(r"sha\d*", word) for word in words):
                continue
            result[key] = _experiment_fields(child)
        return result
    if isinstance(value, list):
        return [_experiment_fields(child) for child in value]
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(_experiment_fields(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(_experiment_fields(row), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def load_json(path: Path):
    return _experiment_fields(strict_json_loads(path.read_text(encoding="utf-8-sig")))


def _new_output(output: str | Path, reserved_names: tuple[str, ...]) -> Path:
    directory = Path(output).resolve()
    if directory.exists() and not directory.is_dir():
        raise ContractError("output_is_not_directory", "Output must be a directory.")
    collisions = [name for name in reserved_names if (directory / name).exists()]
    if collisions:
        raise ContractError("output_already_exists", "Use a fresh output directory to preserve the previous experiment.", files=collisions)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def prepare_experiment(output: str | Path, households: list[dict] | None = None,
                       config: dict | None = None, persona_metadata: dict | None = None,
                       seed: int = DEFAULT_SEED) -> dict:
    """Build complete fixtures/requests and quarantine inputs lacking exact money.

    Raw financial intervals must first be represented by a documented numeric
    overlay; this function never chooses midpoints or changes missingness to zero.
    Descriptive persona fields and their source uncertainty remain in provenance.
    """
    from .scenarios import generate_scenarios, load_synthetic_households

    directory = _new_output(output, ("manifest.json", "scenarios.jsonl", "model_inputs.jsonl", "households_input.jsonl"))
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ContractError("invalid_seed", "The preparation seed must be a nonnegative integer.")
    config = _experiment_fields(copy.deepcopy(config if config is not None else load_json(ROOT / "config" / "default_experiment.json")))
    households = _experiment_fields(copy.deepcopy(households if households is not None else load_synthetic_households()))
    errors, quarantine, valid_households = [], [], []
    write_json(directory / "config.json", config)
    write_jsonl(directory / "households_input.jsonl", households)
    ids = Counter(household.get("household_id") for household in households if isinstance(household, dict) and isinstance(household.get("household_id"), str))
    for index, household in enumerate(households):
        try:
            validate_household(household)
            if ids[household["household_id"]] != 1:
                raise ContractError("duplicate_household_id", "Duplicate household IDs must be resolved without retaining an arbitrary first row.")
            valid_households.append(household)
        except ContractError as exc:
            error = {"stage": "household_preflight", "household_index": index, "household_id": household.get("household_id") if isinstance(household, dict) else None, **exc.as_dict()}
            errors.append(error)
            quarantine.append({"record_kind": "household", "record": household, "error": error})
    group_errors = validate_group_splits(valid_households)
    rejected_groups = {error["holdout_group"] for error in group_errors}
    errors.extend({"stage": "holdout_preflight", **error} for error in group_errors)
    for household in valid_households:
        if private_group(household) in rejected_groups:
            quarantine.append({"record_kind": "household", "record": household, "error": {"code": "holdout_group_crosses_splits", "holdout_group": private_group(household)}})
    valid_households = [household for household in valid_households if private_group(household) not in rejected_groups]
    try:
        scenarios = generate_scenarios(valid_households, config)
    except (ValueError, TypeError, KeyError) as exc:
        errors.append({"stage": "scenario_generation", "code": "scenario_generation_failed", "message": str(exc)})
        scenarios = []
    scenario_ids = Counter(scenario.get("scenario_id") for scenario in scenarios if isinstance(scenario, dict) and isinstance(scenario.get("scenario_id"), str))
    model_inputs, valid_ids = [], []
    for index, scenario in enumerate(scenarios):
        try:
            validate_scenario(scenario)
            if scenario_ids[scenario["scenario_id"]] != 1:
                raise ContractError("duplicate_scenario_id", "All copies of a duplicate scenario ID are quarantined.")
            request = copy.deepcopy(scenario["model_input"])
            model_inputs.append({"scenario_id": scenario["scenario_id"], **request,
                                 "option_order": list(request["questions"]["action"]["criteria"])})
            valid_ids.append(scenario["scenario_id"])
        except ContractError as exc:
            error = {"stage": "scenario_preflight", "scenario_index": index, "scenario_id": scenario.get("scenario_id") if isinstance(scenario, dict) else None, **exc.as_dict()}
            errors.append(error)
            quarantine.append({"record_kind": "scenario", "record": scenario, "error": error})
    all_synthetic = all(household.get("provenance", {}).get("record_type") == "synthetic_test" for household in households)
    persona_metadata = _experiment_fields(copy.deepcopy(persona_metadata or {
        "revision": "synthetic_households_v1" if all_synthetic else "pending_colleague_persona_revision",
        "status": "synthetic_test_only" if all_synthetic else "explicit_overlay_preparation_pending_persona_validation",
        "source_fields_status": "assigned_fixture_values" if all_synthetic else "preserve_per_field_source_uncertainty",
        "numeric_financial_overlay": "explicit_integer_cents_required",
        "formal_sampling_calibration_complete": False,
    }))
    if not isinstance(persona_metadata.get("revision"), str) or not persona_metadata["revision"].strip():
        raise ContractError("missing_persona_revision", "A persona/fixture revision is required.")
    write_jsonl(directory / "scenarios.jsonl", scenarios)
    write_jsonl(directory / "model_inputs.jsonl", model_inputs)
    write_jsonl(directory / "quarantine.jsonl", quarantine)
    write_jsonl(directory / "errors.jsonl", errors)
    write_json(directory / "persona_metadata.json", persona_metadata)
    preflight = {"input_households": len(households), "accepted_households": len(valid_households),
                 "generated_scenarios": len(scenarios), "accepted_scenarios": len(model_inputs),
                 "quarantined_record_count": len(quarantine), "error_count": len(errors),
                 "accepted_scenario_ids": valid_ids, "passed": not errors and bool(model_inputs),
                 "financial_missingness_policy": "Reject/quarantine absent exact flows; never unknown=0 or undocumented bracket midpoint.",
                 "holdout_policy": "All derived personas and scenario variants retain one explicit respondent/persona holdout group and split. Source category is not a holdout group."}
    write_json(directory / "preflight.json", preflight)
    manifest = {"schema_version": SCHEMA_VERSION, "stage": "prepared", "created_utc": _timestamp(),
                "seed": seed, "option_order_policy": "preserve_prepared_order", "persona_metadata": persona_metadata,
                "model_handoff": {"status": "pending_real_model_validation", "native_laya_interface": "Laya choice state/questions",
                                  "renderer_reference_only": RENDERER_REFERENCE,
                                  "checkpoint_candidates_reference_only": ["ya9919/fin-laya", "ya9919/fin-laya-multilingual", "ya9919/fin-laya-mlx", "ya9919/fin-laya-multilingual-mlx"],
                                  "checkpoint": None, "model_revision": None, "tokenizer_revision": None,
                                  "weights_downloaded": False, "real_model_called": False},
                "readiness": {"offline_preparation_complete": preflight["passed"], "formal_population_ready": False,
                              "pending_gates": ["frozen_model_checkpoint_and_renderer_validation", "final_persona_revision_and_explicit_financial_overlay", "persona_quality_ai_and_human_scores", "joint_distribution_and_weight_calibration", "observed_behavior_validation_targets"]},
                "preflight": preflight, "python": platform.python_version()}
    write_json(directory / "manifest.json", manifest)
    return {"output": str(directory), "manifest": manifest, "scenarios": scenarios, "errors": errors}


def read_jsonl(path: Path) -> list:
    rows = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ContractError("blank_jsonl_line", "Prepared JSONL must have one object per line.", file=path.name, line_number=line_number)
            try:
                rows.append(_experiment_fields(strict_json_loads(line)))
            except (ValueError, TypeError) as exc:
                raise ContractError("invalid_prepared_jsonl", "Prepared JSONL contains invalid JSON.", file=path.name, line_number=line_number) from exc
    return rows


def load_prepared(prepared: str | Path) -> tuple[dict, list[dict], dict]:
    directory = Path(prepared).resolve()
    manifest = load_json(directory / "manifest.json")
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("stage") != "prepared":
        raise ContractError("not_a_prepared_experiment", "Expected a prepared experiment manifest.")
    scenarios = read_jsonl(directory / "scenarios.jsonl")
    requests = read_jsonl(directory / "model_inputs.jsonl")
    scenario_by_id = {}
    for scenario in scenarios:
        if not isinstance(scenario, dict) or not isinstance(scenario.get("scenario_id"), str) or not scenario["scenario_id"].strip():
            raise ContractError("invalid_prepared_scenario", "Every saved scenario needs an object and stable scenario_id.")
        if scenario["scenario_id"] in scenario_by_id:
            raise ContractError("duplicate_prepared_scenario", "Duplicate scenario IDs are not accepted.")
        scenario_by_id[scenario["scenario_id"]] = scenario
    request_by_id = {}
    for row in requests:
        if not isinstance(row, dict) or not isinstance(row.get("scenario_id"), str) or not row["scenario_id"].strip():
            raise ContractError("invalid_prepared_request", "Every saved request needs an object and stable scenario_id.")
        scenario_id = row["scenario_id"]
        if scenario_id in request_by_id:
            raise ContractError("duplicate_prepared_request", "Duplicate prepared requests are not accepted.")
        if scenario_id not in scenario_by_id:
            raise ContractError("unknown_prepared_request", "A request refers to no saved scenario.")
        request_scenario = {**scenario_by_id[scenario_id], "model_input": {"state": row.get("state"), "questions": row.get("questions")}}
        validate_scenario(request_scenario)
        if row.get("option_order") != list(row["questions"]["action"]["criteria"]):
            raise ContractError("prepared_option_order_mismatch", "Request option_order must preserve its criteria order.")
        scenario_by_id[scenario_id]["model_input"] = request_scenario["model_input"]
        request_by_id[scenario_id] = row
    if set(request_by_id) != set(manifest["preflight"]["accepted_scenario_ids"]):
        raise ContractError("prepared_request_coverage_mismatch", "Saved requests must cover the accepted scenario IDs exactly.")
    return manifest, scenarios, request_by_id


def read_prediction_receipts(path: str | Path) -> tuple[list[dict], list[dict]]:
    receipts, errors = [], []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            receipt = {"line_number": line_number, "raw_text": line.rstrip("\r\n")}
            try:
                row = strict_json_loads(line)
                clean_row = _experiment_fields(row)
                if clean_row != row:
                    receipt["raw_text"] = json.dumps(clean_row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                row = clean_row
                if not isinstance(row, dict):
                    raise ContractError("prediction_row_not_object", "Each prediction row must be an object.")
                if not isinstance(row.get("scenario_id"), str) or not row["scenario_id"].strip():
                    raise ContractError("missing_prediction_scenario_id", "Every prediction requires a stable scenario_id.")
                receipt.update(status="parsed", scenario_id=row["scenario_id"], parsed=row)
            except (ValueError, TypeError) as exc:
                error = exc.as_dict() if isinstance(exc, ContractError) else {"code": "invalid_prediction_json", "message": "Prediction line is blank, malformed, duplicate-keyed or contains a non-finite JSON value."}
                receipt.update(status="invalid", error=error)
                errors.append({"stage": "prediction_ingest", "line_number": line_number, **error})
            receipts.append(receipt)
    return receipts, errors


def index_prediction_receipts(receipts: list[dict], expected_scenario_ids: set[str]) -> tuple[dict, list[dict]]:
    indexed, errors = defaultdict(list), []
    for receipt in receipts:
        if receipt.get("status") != "parsed":
            continue
        scenario_id = receipt["scenario_id"]
        indexed[scenario_id].append(receipt)
        if scenario_id not in expected_scenario_ids:
            errors.append({"stage": "prediction_coverage", "code": "unknown_scenario_id", "scenario_id": scenario_id,
                           "line_number": receipt["line_number"], "message": "Prediction refers to no prepared scenario; the raw row is retained."})
    for scenario_id, rows in indexed.items():
        if len(rows) > 1:
            errors.append({"stage": "prediction_coverage", "code": "duplicate_prediction", "scenario_id": scenario_id,
                           "line_numbers": [row["line_number"] for row in rows], "message": "All predictions for this duplicate ID are invalidated; no first/last row wins."})
    return dict(indexed), errors


def _markdown_report(report: dict, errors: list[dict]) -> str:
    kind = report["model_metadata"].get("model_kind", "unknown")
    paired = report["paired"]
    lines = ["# 消费贷 One-shot 离线实验结果", "", f"选择来源：`{kind}`。账务结果是所选固定计划的条件计算。",
             "", "本次输出用于检查实验和模型接入流程；缺少真实观察选择标签，尚未识别人群真实金融影响。",
             "", f"完整配对 {paired['complete_pairs']} / {paired['expected_pairs']}；排除配对 {paired['excluded_pairs']}；错误记录 {len(errors)}。",
             "", "所有差值为 intervention − baseline，金额单位为人民币元；JSON保留整数分。",
             "", "| 配对族 | split | 完整/预期 | 权重和 | 冲击期 ΔC | 偿还期 ΔC | 随访期 ΔC | 全窗口 ΔC |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in paired["aggregates"]:
        means = row["weighted_mean_deltas"]
        values = [f"{means[metric] / 100:.2f}" if means.get(metric) is not None else "NA" for metric in (
            "delta_consumption_shock_cents", "delta_consumption_repayment_cents", "delta_consumption_followup_cents", "delta_consumption_total_cents")]
        lines.append(f"| {row['pair_family']} | {row['evaluation_split']} | {row['complete_pair_count']}/{row['expected_pair_count']} | {row['eligible_weight_sum']:.4g} | " + " | ".join(values) + " |")
    lines.extend(["", "加权均值公式：Σ(w × ΔC) / Σ(完整且有效配对的w)。预期权重和、有效权重和及缺失覆盖率见 `paired_report.json`。",
                  "", "synthetic_equal 权重只表示合成测试样本等权；Σ(w × ΔC)不自动等于全国消费增量。",
                  "", "冲击期、偿还期与到期后随访分开报告。冲击时长不同的配对同时保留每月冲击消费差和全窗口差，不能只比较不同长度窗口的总消费。",
                  "", "理论检验逐对报告预期方向、适用条件、反向、平局和差值幅度。必要消费缺口、可选消费缺口、现金耗尽、存款缓冲耗用、新旧债违约/EAD/LGD损失及末期负债见 `metrics.json` 和 `results.jsonl`。",
                  "", "规则基线仅根据已知现金流投影选一次；月度执行不再调用模型。流动性不足是研究结果，结构不合法计划和账务校验失败会明确排除。",
                  "", "`predictions_raw.jsonl`保留原始输入，`prediction_receipts.jsonl`保留行号，`choices.jsonl`保留解析状态；错误预测没有默认补选。", ""])
    return "\n".join(lines)


def run_experiment(prepared: str | Path, output: str | Path,
                   predict_callable: Callable | None = None,
                   model_metadata: dict | None = None,
                   predictions_path: str | Path | None = None) -> dict:
    """Execute a baseline/callable once per scenario, or replay external choices.

    Replay never calls a model.  Missing/duplicate/invalid rows are retained as
    invalid choices; no substitute policy is invoked for them.
    """
    from .engine import simulate

    if predict_callable is not None and predictions_path is not None:
        raise ContractError("ambiguous_prediction_source", "Choose a local callable or a JSONL replay file.")
    directory = _new_output(output, ("manifest.json", "results.jsonl", "choices.jsonl", "predictions_raw.jsonl"))
    manifest, scenarios, requests = load_prepared(prepared)
    external = predict_callable is not None or predictions_path is not None
    metadata = _experiment_fields(copy.deepcopy(model_metadata if model_metadata is not None else (
        baseline_metadata(manifest["seed"], manifest["persona_metadata"]["revision"]) if not external else {})))
    errors = []
    metadata_valid = True
    try:
        validate_model_metadata(metadata, external=external)
        if metadata["persona_revision"] != manifest["persona_metadata"]["revision"]:
            raise ContractError("persona_revision_mismatch", "Run metadata and prepared persona revision disagree.")
        if metadata["option_order_policy"] != manifest["option_order_policy"]:
            raise ContractError("option_order_policy_mismatch", "The run must preserve the frozen request order; prepare a new experiment to alter it.")
        if metadata["seed"] != manifest["seed"]:
            raise ContractError("seed_mismatch", "Run seed must match preparation for reproducibility.")
        if not external and metadata["model_kind"] != "offline_rule_baseline":
            raise ContractError("rule_mislabelled_as_model", "The internal rule comparator must be labelled offline_rule_baseline.")
        if metadata["model_kind"] == "external_model_prediction":
            config = metadata["inference_config"]
            for field in ("max_len", "head_max_len", "option_max_tokens", "precision"):
                if field not in config:
                    raise ContractError("missing_native_inference_setting", "Real model metadata requires actual renderer limits and precision.", field=field)
    except ContractError as exc:
        metadata_valid = False
        errors.append({"stage": "model_preflight", **exc.as_dict()})
        # Never copy credential-bearing or otherwise invalid supplied metadata.
        metadata = {"model_kind": "invalid_or_missing_metadata", "metadata_valid": False,
                    "pending_real_model_validation": True, "persona_revision": manifest["persona_metadata"]["revision"]}
    receipts = []
    prediction_calls = 0
    if predictions_path is not None:
        receipts, ingestion_errors = read_prediction_receipts(predictions_path)
        errors.extend(ingestion_errors)
        (directory / "predictions_raw.jsonl").write_text("".join(receipt["raw_text"] + "\n" for receipt in receipts), encoding="utf-8")
        prediction_source = "external_jsonl_replay_no_model_calls"
    else:
        adapter = PythonCallableAdapter(predict_callable) if predict_callable is not None else RuleBaselineAdapter()
        generated_rows = []
        for scenario in scenarios:
            scenario_id = scenario["scenario_id"]
            if not metadata_valid or scenario_id not in requests:
                continue
            request = requests[scenario_id]
            row = {"scenario_id": scenario_id, "option_order": request["option_order"],
                   "prediction_kind": metadata["model_kind"]}
            started = time.perf_counter()
            response = None
            try:
                validate_scenario(scenario)
                if metadata["model_kind"] == "external_model_prediction":
                    validate_persona_for_real_model(scenario)
                prediction_calls += 1
                response = adapter.predict(scenario)
                row["prediction"] = response
                # Catch output shape/JSON problems without losing coverage or
                # allowing NaN/Infinity into an otherwise valid JSONL artifact.
                json.dumps(row, ensure_ascii=False, allow_nan=False)
            except Exception as exc:
                row.pop("prediction", None)
                if response is not None:
                    row["invalid_response_repr"] = repr(response)
                error = exc.as_dict() if isinstance(exc, ContractError) else {"code": "predict_callable_failed", "message": type(exc).__name__ + ": " + str(exc)}
                row["prediction_error"] = error
                errors.append({"stage": "prediction_call", "scenario_id": scenario_id, **error})
            row["prediction_seconds"] = time.perf_counter() - started
            generated_rows.append(row)
        write_jsonl(directory / "predictions_raw.jsonl", generated_rows)
        receipts, ingestion_errors = read_prediction_receipts(directory / "predictions_raw.jsonl")
        errors.extend(ingestion_errors)
        prediction_source = "local_predict_callable" if predict_callable is not None else "internal_offline_rule_baseline"
    indexed, coverage_errors = index_prediction_receipts(receipts, {scenario["scenario_id"] for scenario in scenarios})
    errors.extend(coverage_errors)
    choices, results, ledgers = [], [], []
    for scenario in scenarios:
        scenario_id = scenario["scenario_id"]
        request = requests.get(scenario_id)
        choice_record = {"scenario_id": scenario_id, "status": "invalid_prediction", "action": None,
                         "prediction_kind": metadata["model_kind"],
                         "option_order": request["option_order"] if request else [],
                         "source_line_numbers": [row["line_number"] for row in indexed.get(scenario_id, [])]}
        failure = None
        try:
            if request is None:
                raise ContractError("scenario_quarantined_in_preparation", "Scenario failed preparation and has no callable request.")
            validate_scenario(scenario)
            if not metadata_valid:
                raise ContractError("model_metadata_preflight_failed", "No choice can enter execution until model/persona metadata is valid.")
            if metadata["model_kind"] == "external_model_prediction":
                validate_persona_for_real_model(scenario)
            rows = indexed.get(scenario_id, [])
            if not rows:
                raise ContractError("missing_prediction", "Exactly one prediction is required for every prepared scenario.")
            if len(rows) != 1:
                raise ContractError("duplicate_prediction", "Duplicate scenario predictions are invalidated rather than selecting first or last.")
            row = rows[0]["parsed"]
            if "prediction_error" in row:
                raise ContractError("prediction_call_failed", "The one permitted prediction call did not return a valid choice.")
            if "option_order" in row and row["option_order"] != request["option_order"]:
                raise ContractError("prediction_option_order_mismatch", "Returned option order differs from the frozen request.")
            kinds = [row.get("prediction_kind")]
            if isinstance(row.get("prediction"), dict):
                kinds.append(row["prediction"].get("prediction_kind"))
            if any(kind is not None and kind != metadata["model_kind"] for kind in kinds):
                raise ContractError("prediction_kind_mismatch", "Prediction and run metadata disagree about rule/stub/model provenance.")
            action = parse_prediction(row, request["option_order"])
            choice_record.update(status="valid", action=action,
                                 external_request_binding="scenario_id_and_option_order" if "option_order" in row else "scenario_id_and_legal_option")
            result = simulate(scenario, action["choice"])
            result.update(status="completed", prediction_kind=metadata["model_kind"],
                          evaluation_split=evaluation_split(scenario["household"]), holdout_group=private_group(scenario["household"]),
                          evaluation_eligible=result.get("structural_plan_feasible") is not False and result.get("accounting_checks_passed") is True,
                          choice_call_count=0 if predictions_path is not None else 1,
                          monthly_model_call_count=0)
            results.append(result)
            for month in result["monthly_ledger"]:
                ledgers.append({"scenario_id": scenario_id, "household_id": scenario["household"]["household_id"], "prediction_kind": metadata["model_kind"], **month})
            if result.get("accounting_checks_passed") is not True:
                errors.append({"stage": "ledger_execution", "scenario_id": scenario_id, "code": "accounting_checks_failed", "message": "Result retained but excluded from aggregates."})
            if result.get("structural_plan_feasible") is False:
                errors.append({"stage": "ledger_execution", "scenario_id": scenario_id, "code": "structurally_invalid_plan", "message": "Requested and clipped executed plan retained; excluded from paired aggregates.", "plan_violations": result.get("plan_violations", [])})
        except Exception as exc:
            error = exc.as_dict() if isinstance(exc, ContractError) else {"code": "ledger_execution_failed", "message": type(exc).__name__ + ": " + str(exc)}
            failure = {"stage": "choice_or_execution", "scenario_id": scenario_id, **error}
            errors.append(failure)
            choice_record["error"] = error
            if choice_record["status"] == "valid":
                choice_record["status"] = "valid_choice_execution_failed"
            results.append({"scenario_id": scenario_id, "pair_id": scenario.get("pair_id"), "pair_family": scenario.get("pair_family"),
                            "variant": scenario.get("variant"), "household_id": scenario.get("household", {}).get("household_id"),
                            "option_id": choice_record["action"]["choice"] if choice_record["action"] else None,
                            "status": "execution_failed" if choice_record["action"] else "invalid_prediction", "error": failure,
                            "evaluation_eligible": False, "prediction_kind": metadata["model_kind"],
                            "monthly_model_call_count": 0})
        choices.append(choice_record)
    report = evaluate_results(scenarios, results, metadata)
    report["prediction_coverage"] = {"expected_scenarios": len(scenarios), "valid_choices": sum(row["status"] in {"valid", "valid_choice_execution_failed"} for row in choices),
                                     "invalid_choices": sum(row["status"] == "invalid_prediction" for row in choices),
                                     "raw_prediction_lines": len(receipts), "actual_prediction_calls": prediction_calls,
                                     "monthly_model_calls": 0, "error_count": len(errors)}
    write_jsonl(directory / "prediction_receipts.jsonl", receipts)
    write_jsonl(directory / "choices.jsonl", choices)
    write_jsonl(directory / "results.jsonl", results)
    write_jsonl(directory / "monthly_ledger.jsonl", ledgers)
    write_jsonl(directory / "errors.jsonl", errors)
    write_json(directory / "model_metadata.json", metadata)
    write_json(directory / "metrics.json", report)
    write_json(directory / "paired_report.json", report["paired"])
    (directory / "report.md").write_text(_markdown_report(report, errors), encoding="utf-8")
    run_manifest = {"schema_version": SCHEMA_VERSION, "stage": "executed", "created_utc": _timestamp(),
                    "prepared_directory": str(Path(prepared).resolve()),
                    "prediction_source": prediction_source, "model_metadata": metadata, "persona_metadata": manifest["persona_metadata"],
                    "seed": manifest["seed"], "option_order_policy": manifest["option_order_policy"],
                    "pending_real_model_validation": metadata.get("pending_real_model_validation", True),
                    "formal_population_ready": False,
                    "real_model_called_by_pipeline": bool(predict_callable is not None and metadata_valid and metadata["model_kind"] == "external_model_prediction" and prediction_calls),
                    "prediction_coverage": report["prediction_coverage"], "paired_coverage": {key: report["paired"][key] for key in ("expected_pairs", "complete_pairs", "excluded_pairs")},
                    "has_errors": bool(errors), "python": platform.python_version()}
    write_json(directory / "manifest.json", run_manifest)
    return {"output": str(directory), "manifest": run_manifest, "report": report, "errors": errors,
            "choices": choices, "results": results}


def demo_experiment(output: str | Path, config: dict | None = None, seed: int = DEFAULT_SEED) -> dict:
    directory = _new_output(output, ("demo_manifest.json",))
    prepared = prepare_experiment(directory / "prepared", config=config, seed=seed)
    run = run_experiment(directory / "prepared", directory / "rule_baseline")
    # Replaying our explicitly labelled baseline verifies the exchange contract;
    # this remains a baseline replay, and is never called a real Laya run.
    replay = run_experiment(directory / "prepared", directory / "baseline_replay",
                            predictions_path=directory / "rule_baseline" / "predictions_raw.jsonl",
                            model_metadata=run["manifest"]["model_metadata"])
    parity = [(row.get("option_id"), row.get("summary"), row.get("monthly_ledger"), row.get("defaults")) for row in run["results"]] == [(row.get("option_id"), row.get("summary"), row.get("monthly_ledger"), row.get("defaults")) for row in replay["results"]] and run["report"]["paired"] == replay["report"]["paired"]
    manifest = {"schema_version": SCHEMA_VERSION, "stage": "offline_demo", "prepared": prepared["manifest"]["preflight"],
                "baseline_output": run["output"], "replay_output": replay["output"], "replay_parity_passed": parity,
                "baseline_has_errors": run["manifest"]["has_errors"], "replay_has_errors": replay["manifest"]["has_errors"],
                "pending_real_model_validation": True, "real_model_called": False, "formal_population_ready": False}
    write_json(directory / "demo_manifest.json", manifest)
    return {"output": str(directory), "manifest": manifest, "prepared": prepared, "run": run, "replay": replay}
