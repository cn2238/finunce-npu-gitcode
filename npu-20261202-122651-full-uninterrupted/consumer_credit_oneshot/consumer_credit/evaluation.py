"""Conditional ledger outcomes, paired contrasts and directional theory checks.

There are no observed household decision labels in the synthetic experiment.
This module therefore computes no behavior accuracy, F1 or causal effect claim.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

from .adapters import evaluation_split, private_group

DELTA_METRICS = {
    "delta_consumption_shock_cents": "actual_consumption_shock_cents",
    "delta_consumption_repayment_cents": "actual_consumption_repayment_cents",
    "delta_consumption_followup_cents": "actual_consumption_followup_cents",
    "delta_consumption_total_cents": "actual_consumption_total_cents",
    "delta_essential_gap_cents": "essential_gap_cents",
    "delta_optional_gap_cents": "optional_gap_cents",
    "delta_new_borrow_cents": "new_borrow_cents",
    "delta_savings_use_cents": "savings_use_cents",
    "delta_old_default_count": "old_default_count",
    "delta_new_default_count": "new_default_count",
    "delta_old_ead_cents": "old_ead_cents",
    "delta_new_ead_cents": "new_ead_cents",
    "delta_old_loss_cents": "old_loss_cents",
    "delta_new_loss_cents": "new_loss_cents",
    "delta_final_old_debt_cents": "final_old_debt_cents",
    "delta_final_new_debt_cents": "final_new_debt_cents",
    "delta_final_cash_cents": "final_cash_cents",
}
SUMMARY_METRICS = tuple(dict.fromkeys(DELTA_METRICS.values()))
METRIC_ALIASES = {
    "shock_consumption_cents": "delta_consumption_shock_cents",
    "repayment_consumption_cents": "delta_consumption_repayment_cents",
    "followup_consumption_cents": "delta_consumption_followup_cents",
    "new_borrow_cents": "delta_new_borrow_cents",
    "delta_consumption_shock": "delta_consumption_shock_cents",
    "delta_consumption_repayment": "delta_consumption_repayment_cents",
    "delta_consumption_followup": "delta_consumption_followup_cents",
    "delta_consumption_total": "delta_consumption_total_cents",
}


def _valid_weight(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _summary_issues(result: dict) -> list[str]:
    issues = []
    summary = result.get("summary")
    if not isinstance(summary, dict):
        return ["missing_summary"]
    for metric in SUMMARY_METRICS:
        value = summary.get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            issues.append("missing_or_nonfinite_metric:" + metric)
    if not isinstance(summary.get("cash_exhausted"), bool):
        issues.append("missing_cash_exhausted_boolean")
    if result.get("accounting_checks_passed") is not True:
        issues.append("accounting_checks_not_passed")
    if result.get("structural_plan_feasible") is False:
        issues.append("structurally_invalid_plan")
    for violation in result.get("plan_violations", []):
        if isinstance(violation, dict) and violation.get("kind") == "structural":
            issues.append("structurally_invalid_plan")
            break
    if result.get("evaluation_eligible") is False:
        issues.append("result_marked_ineligible")
    return sorted(set(issues))


def _theory_checks(scenario: dict, deltas: dict) -> list[dict]:
    expectation = scenario.get("theory_expectation") or {}
    specs = expectation.get("metrics", []) if isinstance(expectation, dict) else []
    if not specs and "theory_target" in scenario:
        specs = [{"metric": scenario["theory_target"], "expected_direction": scenario.get("expected_direction")}]
    checks = []
    for spec in specs:
        original_metric = spec.get("metric")
        metric = METRIC_ALIASES.get(original_metric, original_metric)
        direction = spec.get("expected_direction")
        conditioning = expectation.get("conditioning", [])
        item = {"metric": metric, "expected_direction": direction, "conditioning": conditioning,
                "interpretation": expectation.get("interpretation", "Conditional scenario comparison; not observed behavior validation.")}
        if metric not in deltas or deltas[metric] is None:
            item.update(status="unavailable_metric", delta=None, absolute_magnitude=None)
        else:
            delta = deltas[metric]
            item.update(delta=delta, absolute_magnitude=abs(delta), observed_direction="positive" if delta > 0 else "negative" if delta < 0 else "tie")
            if direction is None:
                item["status"] = "descriptive_no_directional_claim"
            elif direction not in {"nonnegative", "nonpositive"}:
                item["status"] = "unsupported_expected_direction"
            elif delta == 0:
                item["status"] = "tie"
            elif (direction == "nonnegative" and delta > 0) or (direction == "nonpositive" and delta < 0):
                item["status"] = "directionally_consistent"
            else:
                item["status"] = "reverse_direction"
        checks.append(item)
    return checks


def evaluate_pairs(scenarios: Sequence[dict], results: Sequence[dict]) -> dict:
    """Include all expected pairs, exclude incomplete pairs with explicit reasons.

    The pair weight is a single household's weight, verified equal on both sides.
    The reported weighted mean is sum(w * DeltaC) / sum(w), with both denominators
    and coverage shown.  Synthetic unit weights cannot estimate a population total.
    """
    scenario_groups = defaultdict(list)
    for scenario in scenarios:
        scenario_groups[(scenario["pair_family"], scenario["pair_id"])].append(scenario)
    result_groups = defaultdict(list)
    for result in results:
        if isinstance(result, dict) and isinstance(result.get("scenario_id"), str):
            result_groups[result["scenario_id"]].append(result)
    pairs, aggregate_groups = [], defaultdict(list)
    for (family, pair_id), members in sorted(scenario_groups.items()):
        pair = {"pair_family": family, "pair_id": pair_id, "status": "excluded", "exclusion_reasons": [],
                "scenario_ids": [scenario["scenario_id"] for scenario in members]}
        by_variant = defaultdict(list)
        for scenario in members:
            by_variant[scenario["variant"]].append(scenario)
        if set(by_variant) != {"baseline", "intervention"} or any(len(rows) != 1 for rows in by_variant.values()):
            pair["exclusion_reasons"].append("pair_requires_exactly_one_baseline_and_intervention")
            pairs.append(pair)
            continue
        baseline, intervention = by_variant["baseline"][0], by_variant["intervention"][0]
        before_hh, after_hh = baseline["household"], intervention["household"]
        pair.update(household_id=before_hh["household_id"], evaluation_split=evaluation_split(before_hh),
                    holdout_group=private_group(before_hh), weight_kind=before_hh.get("weight_kind", "unspecified"))
        if before_hh["household_id"] != after_hh["household_id"]:
            pair["exclusion_reasons"].append("household_id_mismatch")
        if evaluation_split(before_hh) != evaluation_split(after_hh) or private_group(before_hh) != private_group(after_hh):
            pair["exclusion_reasons"].append("split_or_holdout_group_mismatch")
        bw, aw = before_hh.get("weight"), after_hh.get("weight")
        pair["variant_weights"] = {"baseline": bw, "intervention": aw}
        valid_weight = _valid_weight(bw) and _valid_weight(aw)
        if not valid_weight or bw != aw:
            pair["exclusion_reasons"].append("invalid_or_mismatched_pair_weights")
        if before_hh.get("weight_kind") != after_hh.get("weight_kind"):
            pair["exclusion_reasons"].append("weight_kind_mismatch")
        pair["weight"] = bw if valid_weight and bw == aw else None
        # Different observation windows must be explicit for duration comparisons.
        pair["configured_shock_months"] = {"baseline": baseline["experiment"]["shock_months"], "intervention": intervention["experiment"]["shock_months"]}
        pair["shock_window_comparability"] = "equal_duration" if pair["configured_shock_months"]["baseline"] == pair["configured_shock_months"]["intervention"] else "different_durations_report_total_and_per_month"
        selected_results = []
        for scenario in (baseline, intervention):
            rows = result_groups.get(scenario["scenario_id"], [])
            if len(rows) != 1:
                pair["exclusion_reasons"].append(("missing_result:" if not rows else "duplicate_result:") + scenario["scenario_id"])
                continue
            result = rows[0]
            if result.get("status", "completed") != "completed":
                pair["exclusion_reasons"].append("invalid_result_status:" + scenario["scenario_id"])
            pair["exclusion_reasons"].extend(issue + ":" + scenario["scenario_id"] for issue in _summary_issues(result))
            selected_results.append(result)
        if not pair["exclusion_reasons"] and len(selected_results) == 2:
            before, after = selected_results
            if before.get("prediction_kind") != after.get("prediction_kind"):
                pair["exclusion_reasons"].append("prediction_kind_mismatch")
            else:
                deltas = {delta_name: after["summary"][summary_name] - before["summary"][summary_name] for delta_name, summary_name in DELTA_METRICS.items()}
                deltas["delta_cash_exhausted"] = int(after["summary"]["cash_exhausted"]) - int(before["summary"]["cash_exhausted"])
                before_duration = baseline["experiment"]["shock_months"]
                after_duration = intervention["experiment"]["shock_months"]
                deltas["delta_consumption_shock_per_month_cents"] = (after["summary"]["actual_consumption_shock_cents"] / after_duration - before["summary"]["actual_consumption_shock_cents"] / before_duration) if before_duration and after_duration else None
                pair.update(status="complete", prediction_kind=before.get("prediction_kind", "unspecified"),
                            baseline_choice=before.get("option_id"), intervention_choice=after.get("option_id"),
                            deltas=deltas, theory_checks=_theory_checks(intervention, deltas),
                            windows={"baseline": before.get("windows", before["summary"].get("windows")), "intervention": after.get("windows", after["summary"].get("windows"))})
                pair["metric_unavailability"] = {"delta_consumption_shock_per_month_cents": "A zero-month shock has no per-month shock-consumption mean."} if not before_duration or not after_duration else {}
        if pair["exclusion_reasons"]:
            pair["exclusion_reasons"] = sorted(set(pair["exclusion_reasons"]))
        key = (family, pair["evaluation_split"], pair["weight_kind"])
        aggregate_groups[key].append(pair)
        pairs.append(pair)
    aggregates = []
    for (family, split, weight_kind), rows in sorted(aggregate_groups.items()):
        eligible = [row for row in rows if row["status"] == "complete"]
        expected_weight = sum(row["weight"] for row in rows if row.get("weight") is not None)
        eligible_weight = sum(row["weight"] for row in eligible)
        aggregate = {"pair_family": family, "evaluation_split": split, "weight_kind": weight_kind,
                     "expected_pair_count": len(rows), "complete_pair_count": len(eligible), "excluded_pair_count": len(rows) - len(eligible),
                     "expected_weight_sum": expected_weight, "eligible_weight_sum": eligible_weight,
                     "pair_coverage": len(eligible) / len(rows),
                     "weighted_coverage_among_valid_weights": eligible_weight / expected_weight if expected_weight else None,
                     "weights_with_unknown_denominator_count": sum(row.get("weight") is None for row in rows),
                     "independent_holdout_group_count": len({row["holdout_group"] for row in eligible}),
                     "weight_formula": "weighted_mean = sum(pair_weight * (intervention - baseline)) / sum(eligible_pair_weight)",
                     "weighted_sum_interpretation": "Descriptive sum of weight times paired difference; a population total requires independently verified expansion weights.",
                     "synthetic_weights_are_population_weights": False if weight_kind.startswith("synthetic") else None,
                     "weighted_mean_deltas": {}, "unweighted_mean_deltas": {}, "weighted_sum_deltas": {}, "metric_coverage": {}, "theory": []}
        if eligible:
            for metric in eligible[0]["deltas"]:
                measured = [row for row in eligible if row["deltas"].get(metric) is not None and isinstance(row["deltas"][metric], (int, float)) and math.isfinite(row["deltas"][metric])]
                metric_weight = sum(row["weight"] for row in measured)
                numerator = sum(row["weight"] * row["deltas"][metric] for row in measured)
                aggregate["weighted_sum_deltas"][metric] = numerator if measured else None
                aggregate["weighted_mean_deltas"][metric] = numerator / metric_weight if metric_weight else None
                aggregate["unweighted_mean_deltas"][metric] = sum(row["deltas"][metric] for row in measured) / len(measured) if measured else None
                aggregate["metric_coverage"][metric] = {"eligible_pair_count": len(measured), "unavailable_pair_count": len(eligible) - len(measured), "eligible_weight_sum": metric_weight}
            theory_groups = defaultdict(list)
            for pair in eligible:
                for check in pair["theory_checks"]:
                    theory_groups[(check["metric"], check["expected_direction"])].append((pair["weight"], check))
            for (metric, direction), checks in sorted(theory_groups.items(), key=lambda item: str(item[0])):
                statuses = defaultdict(int)
                status_weights = defaultdict(float)
                for weight, check in checks:
                    statuses[check["status"]] += 1
                    status_weights[check["status"]] += weight
                finite_checks = [(weight, check) for weight, check in checks if check["delta"] is not None]
                denominator = sum(weight for weight, _ in finite_checks)
                aggregate["theory"].append({"metric": metric, "expected_direction": direction, "comparison_count": len(checks),
                                             "status_counts": dict(statuses), "status_weight_sums": dict(status_weights),
                                             "mean_signed_delta": sum(weight * check["delta"] for weight, check in finite_checks) / denominator if denominator else None,
                                             "mean_absolute_magnitude": sum(weight * check["absolute_magnitude"] for weight, check in finite_checks) / denominator if denominator else None,
                                             "conditioning": [check["conditioning"] for _, check in checks],
                                             "interpretation": "Directional and magnitude checks under stated conditions, with ties reported separately; no observed behavioral target."})
        aggregates.append(aggregate)
    return {"contrast": "intervention_minus_baseline", "unit": "one household within one fixed pair family",
            "expected_pairs": len(pairs), "complete_pairs": sum(pair["status"] == "complete" for pair in pairs),
            "excluded_pairs": sum(pair["status"] != "complete" for pair in pairs), "pairs": pairs, "aggregates": aggregates,
            "missingness_policy": "Incomplete, duplicated, structurally invalid or accounting-invalid pairs remain in coverage and exclusion reports; they receive no imputed choice or outcome."}


def evaluate_results(scenarios: Sequence[dict], results: Sequence[dict], model_metadata: dict | None = None) -> dict:
    pairs = evaluate_pairs(scenarios, results)
    scenario_by_id = {scenario["scenario_id"]: scenario for scenario in scenarios}
    groups = defaultdict(list)
    excluded = []
    for result in results:
        scenario = scenario_by_id.get(result.get("scenario_id"))
        issues = _summary_issues(result)
        if result.get("status", "completed") != "completed":
            issues.append("invalid_result_status")
        if scenario is None:
            issues.append("unknown_scenario_id")
        elif not _valid_weight(scenario["household"].get("weight")):
            issues.append("invalid_outcome_weight")
        if issues:
            excluded.append({"scenario_id": result.get("scenario_id"), "reasons": sorted(set(issues))})
            continue
        household = scenario["household"]
        key = (scenario["pair_family"], scenario["variant"], evaluation_split(household), household.get("weight_kind", "unspecified"), result.get("prediction_kind", "unspecified"))
        groups[key].append((household["weight"], result))
    outcomes = []
    for (family, variant, split, weight_kind, prediction_kind), rows in sorted(groups.items()):
        denominator = sum(weight for weight, _ in rows)
        outcomes.append({"pair_family": family, "variant": variant, "evaluation_split": split,
                         "weight_kind": weight_kind, "prediction_kind": prediction_kind, "n": len(rows), "weight_sum": denominator,
                         "weighted_mean": {metric: sum(weight * result["summary"][metric] for weight, result in rows) / denominator for metric in SUMMARY_METRICS},
                         "weighted_cash_exhaustion_share": sum(weight * int(result["summary"]["cash_exhausted"]) for weight, result in rows) / denominator,
                         "cash_exhaustion_event_count": sum(result["summary"].get("cash_exhaustion_count", int(result["summary"]["cash_exhausted"])) for _, result in rows)})
    return {"evaluation_kind": "conditional_financial_outcomes_and_paired_theory_checks",
            "model_metadata": model_metadata or {}, "outcome_kind": "rule_computed_conditional_outcome",
            "observed_behavior_validation": {"available": False, "reason": "No observed one-shot household decisions were supplied. Theory checks and synthetic accounting outcomes do not validate real choice accuracy."},
            "population_effect_identified": False, "monetary_unit": "CNY cents",
            "outcome_aggregates": outcomes, "outcome_exclusions": excluded, "paired": pairs,
            "windows_note": "Use ledger-provided nonoverlapping shock, repayment and post-maturity follow-up windows. Longer shock-duration pairs also report shock consumption per month and horizon total."}
