"""Assign a simple controlled financial scenario to each delivered persona row.

This converter supplies accounting inputs, not estimates of missing real debt
contracts. It writes rows as they are read and does not run an inference model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any

from .adapters import validate_household
from .engine import quote_loan
from .population import bracket_interval
from .scenarios import _PUBLIC_PROFILE_FIELDS

_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "financial_overlay.json"


def _round_ratio(value: int, numerator: int, denominator: int) -> int:
    return (value * numerator + denominator // 2) // denominator


def load_policy(path: str | Path | None = None) -> dict:
    policy = json.loads(Path(path or _DEFAULT_CONFIG).read_text(encoding="utf-8-sig"))
    if not isinstance(policy, dict) or not isinstance(policy.get("policy_name"), str) or not policy["policy_name"].strip():
        raise ValueError("Financial policy needs a readable policy_name")
    for key in ("open_bracket_lower_multiplier_bps", "debt_bracket_position_bps",
                "essential_consumption_share_bps", "liquid_financial_asset_share_bps",
                "mixed_housing_mortgage_share_bps",
                "missing_annual_income_cents", "missing_consumption_income_ratio_bps",
                "missing_assets_income_months", "missing_debt_principal_cents"):
        value = policy.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if policy["open_bracket_lower_multiplier_bps"] <= 10000:
        raise ValueError("An open bracket representative must be above its lower bound")
    if not 0 < policy["debt_bracket_position_bps"] <= 10000:
        raise ValueError("debt_bracket_position_bps must be in 1..10000")
    for key in ("essential_consumption_share_bps", "liquid_financial_asset_share_bps",
                "mixed_housing_mortgage_share_bps"):
        if policy[key] > 10000:
            raise ValueError(f"{key} must be in 0..10000")
    if policy["missing_annual_income_cents"] == 0:
        raise ValueError("The explicit reference income must be positive")
    for kind in ("housing", "other"):
        contract = policy.get("old_debt_contracts", {}).get(kind, {})
        quote_loan(100, contract.get("annual_rate_bps"), contract.get("term_months"))
    return policy


def _amount(row: dict, field: str, fallback_cents: int, policy: dict,
            position_bps: int = 5000) -> tuple[int, dict]:
    raw = row.get(field, "unknown")
    raw = "unknown" if raw is None or not str(raw).strip() else str(raw).strip()
    interval = bracket_interval(field, raw)
    if interval is None or interval["kind"] == "negative_observed":
        return fallback_cents, {"raw_input": raw, "rule": "explicit_reference_for_missing_or_negative",
                                "reference_assigned": True, "amount_cents": fallback_cents}
    lower = int(interval["lower"] * 100)
    if interval["upper"] is None:
        amount = _round_ratio(lower, policy["open_bracket_lower_multiplier_bps"], 10000)
        rule = "open_bracket_lower_times_disclosed_multiplier"
    else:
        upper = int(interval["upper"] * 100)
        amount = lower + _round_ratio(upper - lower, position_bps, 10000)
        rule = "observed_zero" if upper == lower else "disclosed_within_bracket_position"
    return amount, {"raw_input": raw, "rule": rule, "reference_assigned": False,
                    "amount_cents": amount}


def assign_household(row: dict, row_number: int, policy: dict | None = None) -> dict:
    """Use automatic row numbering; source IDs are neither required nor copied."""
    if isinstance(row_number, bool) or not isinstance(row_number, int) or row_number < 1:
        raise ValueError("row_number must be a positive integer")
    policy = policy or load_policy()
    annual_income, income_note = _amount(row, "income.household_income_bracket",
                                         policy["missing_annual_income_cents"], policy)
    monthly_income = _round_ratio(annual_income, 1, 12)
    fallback_consumption = _round_ratio(annual_income, policy["missing_consumption_income_ratio_bps"], 10000)
    annual_consumption, consumption_note = _amount(row, "consumption.total", fallback_consumption, policy)
    monthly_consumption = _round_ratio(annual_consumption, 1, 12)
    assets, assets_note = _amount(row, "extended.financial_asset_bracket",
                                  monthly_income * policy["missing_assets_income_months"], policy)
    principal, debt_note = _amount(row, "extended.debt_amount_bracket",
                                   policy["missing_debt_principal_cents"], policy,
                                   policy["debt_bracket_position_bps"])
    raw_type = str(row.get("extended.debt_type", "unknown") or "unknown").strip()
    types = {value.strip() for value in raw_type.split("|") if value.strip()}
    contract_kind = "housing" if types == {"housing"} else "mixed_housing" if "housing" in types else "other"
    debts = []
    if principal:
        if contract_kind == "mixed_housing":
            housing_principal = _round_ratio(principal, policy["mixed_housing_mortgage_share_bps"], 10000)
            components = (("housing", housing_principal), ("other", principal - housing_principal))
            debt_note.update({
                "housing_principal_share_bps_assigned": policy["mixed_housing_mortgage_share_bps"],
                "composition_is_assigned_not_observed": True,
                "composition_basis": "Scenario design: the household-specific housing share is not identified by the economic sources.",
            })
        else:
            components = ((contract_kind, principal),)
        for kind, component_principal in components:
            if component_principal == 0:
                continue
            contract = policy["old_debt_contracts"][kind]
            quote = quote_loan(component_principal, contract["annual_rate_bps"], contract["term_months"])
            debts.append({"debt_id": f"old_{kind}", "principal_cents": component_principal,
                          "annual_rate_bps": contract["annual_rate_bps"], "term_months": contract["term_months"],
                          "monthly_payment_cents": quote["monthly_payment_cents"], "first_due_month": 0,
                          "opening_arrears": []})
    debt_note.update({"raw_type": raw_type, "contract_assignment": contract_kind if debts else "none",
                      "first_due_month_assumed": 0, "opening_arrears_assumed": "none",
                      "contract_is_assigned_not_observed": bool(debts)})
    try:
        weight = float(row.get("provenance.weight", row.get("weight", "")))
    except (TypeError, ValueError):
        weight = 0.0
    provided_weight = math.isfinite(weight) and weight > 0
    if not provided_weight:
        weight = 1.0
    essential = _round_ratio(monthly_consumption, policy["essential_consumption_share_bps"], 10000)
    liquid = _round_ratio(assets, policy["liquid_financial_asset_share_bps"], 10000)
    assets_note.update({"liquid_share_bps_assigned": policy["liquid_financial_asset_share_bps"],
                       "liquidity_basis": "Scenario proxy based on aggregate urban deposit composition; not observed household cash availability."})
    household = {
        "household_id": f"row_{row_number:06d}",
        "persona_text": str(row.get("persona_text") or row.get("persona") or ""),
        "profile": {key: value for key, value in row.items() if key in _PUBLIC_PROFILE_FIELDS and value is not None},
        "monthly_income_cents": monthly_income, "liquid_cash_cents": liquid,
        "noncash_assets_cents": assets - liquid, "essential_spending_cents": essential,
        "adjustable_spending_cents": monthly_consumption - essential, "existing_debts": debts,
        "weight": weight,
        "weight_kind": "provided_persona_weight_unverified_population" if provided_weight else "equal_weight_for_panel",
        "evaluation_split": "unassigned",
        "provenance": {"record_type": "persona_with_assigned_financial_scenario", "policy_name": policy["policy_name"]},
        "assigned_fields": {"income": income_note, "consumption": consumption_note,
                            "financial_assets": assets_note, "old_debt": debt_note,
                            "interpretation": "Historical persona descriptions are retained; current financial amounts and old debt contracts are experimental assignments. Consumption excludes all debt payments."},
    }
    validate_household(household)
    return household


def convert_csv(source: str | Path, output: str | Path, policy: dict | None = None,
                persona_revision: str = "delivered_persona_sample") -> dict:
    policy = deepcopy(policy or load_policy())
    if not isinstance(persona_revision, str) or not persona_revision.strip():
        raise ValueError("persona_revision must be a readable nonempty name")
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter({"rows": 0, "provided_weight_rows": 0, "equal_weight_rows": 0,
                      "baseline_consumption_exceeds_income_rows": 0,
                      "baseline_consumption_plus_debt_exceeds_income_rows": 0,
                      "old_debt_payment_exceeds_income_rows": 0})
    references, contracts = Counter(), Counter()
    with source.open(encoding="utf-8-sig", newline="") as source_handle, (output / "households.jsonl").open("w", encoding="utf-8", newline="\n") as destination:
        reader = csv.DictReader(source_handle)
        if not reader.fieldnames or any(not name.strip() for name in reader.fieldnames) or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Persona CSV requires unique named columns")
        for row_number, row in enumerate(reader, 1):
            if None in row:
                raise ValueError(f"CSV row {row_number} has extra unnamed values")
            try:
                household = assign_household(row, row_number, policy)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Persona row {row_number}: {exc}") from exc
            destination.write(json.dumps(household, ensure_ascii=False, allow_nan=False) + "\n")
            counts["rows"] += 1
            counts["provided_weight_rows" if household["weight_kind"].startswith("provided") else "equal_weight_rows"] += 1
            consumption = household["essential_spending_cents"] + household["adjustable_spending_cents"]
            payment = sum(debt["monthly_payment_cents"] for debt in household["existing_debts"])
            counts["baseline_consumption_exceeds_income_rows"] += consumption > household["monthly_income_cents"]
            counts["baseline_consumption_plus_debt_exceeds_income_rows"] += consumption + payment > household["monthly_income_cents"]
            counts["old_debt_payment_exceeds_income_rows"] += payment > household["monthly_income_cents"]
            contracts[household["assigned_fields"]["old_debt"]["contract_assignment"]] += 1
            for field in ("income", "consumption", "financial_assets", "old_debt"):
                references[field] += household["assigned_fields"][field]["reference_assigned"]
    if not counts["rows"]:
        raise ValueError("Persona CSV has no data rows")
    summary = {"policy_name": policy["policy_name"], **dict(counts), "explicit_reference_rows": dict(references),
               "old_debt_contract_groups": dict(contracts), "logical_credit_access_decisions": 2 * counts["rows"],
               "mixed_debt_composition": {"housing_share_bps_assigned": policy["mixed_housing_mortgage_share_bps"],
                                           "basis": "Scenario design; household-specific composition is not identified by the sources."},
               "household_numbering": "CSV row order, row_000001 onward",
               "interpretation": "Controlled persona choices and conditional financial outcomes; assigned old contracts do not predict real household default rates.",
               "financial_scenario_policy": policy}
    metadata = {"revision": persona_revision, "record_type": "persona_with_assigned_financial_scenario",
                "financial_scenario_policy": policy["policy_name"], "rows": counts["rows"],
                "source_ids_required": False, "weight_status": "Provided weights retained; otherwise equal panel weights. Population representativeness is not established.",
                "persona_financial_status": "Historical descriptions; present numeric budget and debt contracts are explicitly assigned."}
    for filename, content in (("summary.json", summary), ("persona_metadata.json", metadata)):
        (output / filename).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--persona-revision", default="delivered_persona_sample")
    args = parser.parse_args(argv)
    summary = convert_csv(args.persona_csv, args.output, load_policy(args.config), args.persona_revision)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
