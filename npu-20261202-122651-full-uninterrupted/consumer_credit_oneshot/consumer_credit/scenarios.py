"""Matched consumer-credit scenarios and budgeted, complete one-shot plans.

The menu is an experimental construction, not an estimated choice set. The
default keeps legally approved plans with subsequent consumption or debt gaps.
A separate sensitivity menu screens for full-horizon affordability. Planning
uses the engine's dated dues and exact quotes; no model is called here.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any

from .engine import quote_loan, simulate


SCHEMA_VERSION = "consumer_credit_oneshot_v1"
_ROOT = Path(__file__).resolve().parents[1]
_MAIN_FAMILY = "credit_access"
_THEORY_FAMILIES = ("borrowing_cost", "liquidity", "shock_duration", "shock_persistence")
_PUBLIC_PROFILE_FIELDS = {
    "household_size", "urban_rural", "region", "housing_tenure", "has_child_under_18",
    "has_elder_65plus", "age_group", "gender", "education", "employment_status",
    "marital_status", "occupation", "risk_preference", "financial_literacy",
    "spending_priority", "spending_priorities", "cash_buffer_priority", "debt_attitude",
    "time_preference", "borrowing_attitude", "income_expectations", "planning_horizon",
    "household.household_size", "household.urban_rural", "household.region",
    "household.housing_tenure", "household.has_child_under_18", "household.has_elder_65plus",
    "decision_maker.age_group", "decision_maker.gender", "decision_maker.education",
    "decision_maker.employment_status", "decision_maker.marital_status", "decision_maker.occupation",
    "extended.risk_preference", "extended.financial_literacy", "extended.income_expenditure_status",
    "extended.investment_activity", "extended.general_trust", "extended.insurance_coverage",
}
_PUBLIC_PROFILE_GROUPS = {
    "household": {"household_size", "urban_rural", "region", "housing_tenure", "has_child_under_18", "has_elder_65plus"},
    "decision_maker": {"age_group", "gender", "education", "employment_status", "marital_status", "occupation"},
    "preferences": {"risk_preference", "financial_literacy", "spending_priority", "spending_priorities", "cash_buffer_priority", "debt_attitude", "time_preference", "borrowing_attitude", "income_expectations", "planning_horizon"},
    "extended": {"risk_preference", "financial_literacy", "income_expenditure_status", "investment_activity", "general_trust", "insurance_coverage"},
}
_PRIVATE_TEXT_MARKER = re.compile(
    r"(?i)\b(?:source[_ .-]?(?:id|group|dataset|wave)|donor[_ .-]?(?:id|group|record)|"
    r"household[_ .-]?id|persona[_ .-]?id|provenance|record[_ .-]?type|_household_key|_source_group)\b"
    r"|\b(?:split|weight|weight_kind|survey_weight)\s*[:=]"
    r"|(?:来源\s*ID|供体\s*ID|样本\s*ID|家庭\s*ID|画像\s*ID|家庭编号|来源标识|抽样权重|训练划分|测试划分|权重\s*[:：=])"
)


def _private_identifiers(household: dict) -> set[str]:
    values = set()

    def collect(value: Any, private: bool = False) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                key = str(key).lower()
                flagged = private or key.endswith("_id") or key.endswith("_ids") or key in {"sourceid", "donorid", "householdid", "personaid", "source_group", "_household_key", "_source_group", "donor", "donor_group"}
                collect(item, flagged)
        elif isinstance(value, list):
            for item in value:
                collect(item, private)
        elif private and isinstance(value, (str, int)) and not isinstance(value, bool):
            text = str(value)
            if text:
                values.add(text)

    collect(household)
    return values


def _public_persona(household: dict, language: str) -> dict:
    """Only explicitly public narrative and whitelisted descriptions are visible."""
    private_ids = _private_identifiers(household)

    def safe_text(value: str) -> str:
        if _PRIVATE_TEXT_MARKER.search(value) or any(re.search(r"(?<!\w)" + re.escape(identifier) + r"(?!\w)", value) for identifier in private_ids):
            raise ValueError("public persona text/profile value contains private source/ID/weight/split/donor metadata")
        return value.strip()

    def public_value(value: Any) -> Any:
        if isinstance(value, str):
            return safe_text(value)
        if isinstance(value, (int, bool)):
            return value
        if isinstance(value, list) and len(value) <= 8 and all(isinstance(item, (str, int, bool)) for item in value):
            return [public_value(item) for item in value]
        raise ValueError("public profile fields must contain categorical scalars or short lists, without nested private metadata")

    profile = household.get("profile", {})
    if not isinstance(profile, dict):
        raise ValueError("household profile must be a dictionary")
    public_profile = {}
    for key, value in profile.items():
        if key in _PUBLIC_PROFILE_FIELDS:
            public_profile[key] = public_value(value)
        elif key in _PUBLIC_PROFILE_GROUPS:
            if not isinstance(value, dict):
                raise ValueError(f"public profile group {key} must be a dictionary")
            selected = {field: public_value(item) for field, item in value.items() if field in _PUBLIC_PROFILE_GROUPS[key]}
            if selected:
                public_profile[key] = selected
    narrative = household.get("persona_text", "")
    if isinstance(narrative, dict):
        if set(narrative) - {"zh", "en"} or not all(isinstance(value, str) for value in narrative.values()):
            raise ValueError("persona_text language mapping must contain only zh/en public strings")
        for value in narrative.values():
            safe_text(value)
        narrative = narrative.get(language, "")
    if not isinstance(narrative, str):
        raise ValueError("persona_text must be a public string or zh/en string mapping")
    narrative = safe_text(narrative)
    # Preserve the delivered persona. Actual tokenizer/transport capacity is
    # checked at model handoff, rather than imposing an arbitrary character cap.
    if not narrative and not public_profile:
        return {
            "status": "pending_persona_delivery",
            "text": "正式persona尚未交付；当前仅给定预算，不推断画像或偏好。" if language == "zh" else "The formal persona is pending; only a budget is supplied, with no inferred traits or preferences.",
        }
    result = {"status": "public_persona_provided" if narrative else "public_profile_provided_text_pending"}
    if narrative:
        result["text"] = narrative
    if public_profile:
        result["public_profile"] = public_profile
    return result


def _int(value: Any, name: str, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def _merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


@lru_cache(maxsize=1)
def _default_config() -> dict:
    return json.loads((_ROOT / "config" / "default_experiment.json").read_text(encoding="utf-8-sig"))


def load_default_config() -> dict:
    """Return a fresh copy of the explicitly assigned default conditions."""
    return deepcopy(_default_config())


def load_theory_config() -> dict:
    """Explicitly opt into independent theory checks outside the main panel."""
    overrides = json.loads((_ROOT / "config" / "theory_checks.json").read_text(encoding="utf-8-sig"))
    return _merge(load_default_config(), overrides)


def load_synthetic_households() -> list[dict]:
    """Load assigned test combinations; these records are never real personas."""
    content = json.loads((_ROOT / "data" / "synthetic_households.json").read_text(encoding="utf-8-sig"))
    if content.get("record_type") != "synthetic_test":
        raise ValueError("fixture file must be labeled synthetic_test")
    households = content.get("households")
    if not isinstance(households, list):
        raise ValueError("fixture households must be a list")
    return deepcopy(households)


def _validate_household(household: dict) -> None:
    if not isinstance(household, dict):
        raise ValueError("each household must be a dictionary")
    if not isinstance(household.get("household_id"), str) or not household["household_id"]:
        raise ValueError("household_id must be a nonempty pseudonymous string")
    for name in ("monthly_income_cents", "liquid_cash_cents", "essential_spending_cents", "adjustable_spending_cents"):
        _int(household.get(name), name)
    if "noncash_assets_cents" in household:
        _int(household["noncash_assets_cents"], "noncash_assets_cents")
    weight = household.get("weight")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("household weight must be positive and finite")
    if not isinstance(household.get("existing_debts"), list):
        raise ValueError("existing_debts must be a list")
    if not isinstance(household.get("provenance"), dict) or not household["provenance"]:
        raise ValueError("household provenance must explicitly identify observed/assigned/missing fields")
    _public_persona(household, "zh")


def _validate_config(config: dict) -> None:
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported scenario schema_version")
    if config.get("language") not in {"zh", "en"}:
        raise ValueError("language must be zh or en")
    experiment = config["experiment"]
    date.fromisoformat(experiment["start_date"])
    _int(experiment["income_drop_bps"], "income_drop_bps", maximum=10_000)
    _int(experiment["shock_months"], "shock_months")
    _int(experiment["horizon_months"], "horizon_months", 1)
    if experiment["recovery_type"] not in {"full", "none"}:
        raise ValueError("recovery_type must be full or none")
    offer = experiment["loan_offer"]
    for name in ("limit_cents", "annual_rate_bps", "first_due_month", "fee_cents"):
        _int(offer[name], f"loan_offer.{name}")
    _int(offer["term_months"], "loan_offer.term_months", 1)
    if not isinstance(offer.get("approved"), bool):
        raise ValueError("loan_offer.approved must be a boolean")
    design = config["option_design"]
    if design.get("menu_mode") not in {"structural_choice_menu", "future_feasible_sensitivity"}:
        raise ValueError("option_design.menu_mode must be structural_choice_menu or future_feasible_sensitivity")
    for name in ("conserve_shock_adjustable_ratio_bps", "bridge_shock_adjustable_ratio_bps", "conserve_cash_floor_ratio_bps", "smooth_cash_floor_ratio_bps", "loan_preserve_cash_floor_ratio_bps"):
        _int(design[name], f"option_design.{name}", maximum=10_000)
    for family, spec in config["theory_pairs"].items():
        if family not in _THEORY_FAMILIES or not isinstance(spec, dict):
            raise ValueError(f"unknown theory family: {family}")
        if not isinstance(spec.get("enabled"), bool):
            raise ValueError(f"{family}.enabled must be a boolean")
        if family == "borrowing_cost":
            for key in ("baseline_annual_rate_bps", "intervention_annual_rate_bps"):
                _int(spec[key], f"{family}.{key}")
        elif family == "liquidity":
            for key in ("baseline_liquid_share_bps", "intervention_liquid_share_bps"):
                _int(spec[key], f"{family}.{key}", maximum=10_000)
        elif family == "shock_duration":
            for key in ("baseline_shock_months", "intervention_shock_months"):
                _int(spec[key], f"{family}.{key}")
        elif family == "shock_persistence":
            for key in ("baseline_recovery_type", "intervention_recovery_type"):
                if spec[key] not in {"full", "none"}:
                    raise ValueError(f"{family}.{key} must be full or none")


def _required_horizon(household: dict, experiment: dict) -> int:
    """Cover the new consumer loan and follow-up, not every old debt maturity.

    Existing mortgages keep billing through the common observation window and
    may retain principal at its end. Their lifetime does not lengthen this study.
    """
    offer = experiment["loan_offer"]
    latest_due = offer["first_due_month"] + offer["term_months"] - 1
    return max(experiment["horizon_months"], latest_due + 4, experiment["shock_months"])


def _temporary_option(path: list[int], principal: int, offer: dict) -> dict:
    quote = quote_loan(principal, offer["annual_rate_bps"], offer["term_months"], offer["fee_cents"] if principal else 0)
    return {
        "option_id": "__budget__",
        "label_zh": "预算核验", "label_en": "Budget check",
        "new_borrow_cents": principal,
        "adjustable_spending_path_cents": path,
        "planned_savings_use_cents": 0,
        "loan_payment_cents": quote["monthly_payment_cents"],
    }


class _Budget:
    """Cumulative intended cash, using engine dues rather than a second ledger."""

    def __init__(self, scenario: dict):
        self.scenario = scenario
        self.experiment = scenario["experiment"]
        self.offer = self.experiment["loan_offer"]
        self.horizon = self.experiment["horizon_months"]
        self.initial_cash = scenario["household"]["liquid_cash_cents"]
        self._quotes: dict[int, dict] = {}
        reference = deepcopy(scenario)
        reference["options"] = [_temporary_option([0] * self.horizon, 0, self.offer)]
        zero_result = simulate(reference, "__budget__")
        self.base_balances = []
        cash = self.initial_cash
        for row in zero_result["monthly_ledger"]:
            # Opening arrears are dated old dues, paid at m0 if possible. Future
            # rows use newly scheduled dues, so an arrear is never subtracted twice.
            old_due = row["old_debt_due_before_payment_cents"] if row["month_index"] == 0 else row["scheduled_old_debt_due_cents"]
            cash += row["income_cents"] - row["essential_planned_cents"] - old_due
            self.base_balances.append(cash)

    def quote(self, principal: int) -> dict:
        if principal not in self._quotes:
            self._quotes[principal] = quote_loan(
                principal, self.offer["annual_rate_bps"], self.offer["term_months"],
                self.offer["fee_cents"] if principal else 0,
            )
        return self._quotes[principal]

    def balances(self, path: list[int], principal: int) -> list[int]:
        quote = self.quote(principal)
        first_due = self.offer["first_due_month"]
        optional_total, new_due_total = 0, 0
        balances = []
        for month, base_cash in enumerate(self.base_balances):
            optional_total += path[month]
            index = month - first_due
            if 0 <= index < self.offer["term_months"]:
                new_due_total += quote["payment_schedule_cents"][index]
            balances.append(base_cash - optional_total + quote["net_disbursement_cents"] - new_due_total)
        return balances

    def minimal_loan(self, path: list[int], cash_floor: int) -> int | None:
        """Find the smallest bridge that also survives its complete repayment.

        Before maturity, principal must cover each dated cumulative cash deficit
        plus that principal's quoted installments. Iterating this lower bound
        starts below every feasible solution. The post-maturity constraint is
        checked separately: extra borrowing cannot add resources after its full
        principal and nonnegative cost have been repaid. This deliberately does
        not assume that larger loans are globally more feasible.
        """
        unfinanced = self.balances(path, 0)
        if min(unfinanced) >= cash_floor:
            return 0
        if not self.experiment["credit_available"] or not self.offer["approved"]:
            return None
        limit, fee = self.offer["limit_cents"], self.offer["fee_cents"]
        last_due = self.offer["first_due_month"] + self.offer["term_months"] - 1
        if last_due == 0 or limit <= 0:
            return None
        if any(balance < cash_floor + fee for balance in unfinanced[last_due:]):
            return None
        principal = max(fee, 1, max(cash_floor - balance + fee for balance in unfinanced[:last_due]))
        while principal <= limit:
            balances = self.balances(path, principal)
            early_gap = max([0] + [cash_floor - value for value in balances[:last_due]])
            if early_gap:
                principal += early_gap
                continue
            if min(balances) >= cash_floor:
                return principal
            # Integer interest rounding can make total cost vary by a few cents
            # between adjacent principals. Check this small local rounding band;
            # a large post-maturity deficit cannot be repaired by more credit.
            late_gap = max(cash_floor - value for value in balances[last_due:])
            band = 2 * self.offer["term_months"] + 1
            if late_gap <= band:
                for candidate in range(principal + 1, min(limit, principal + band) + 1):
                    if min(self.balances(path, candidate)) >= cash_floor:
                        return candidate
            return None
        return None

    def shock_window_loan(self, path: list[int], cash_floor: int) -> int:
        """Finance the initial shock window, without screening later repayment.

        The authorized limit caps the requested bridge even if it cannot meet
        every target in that window. Such liquidity gaps remain execution results.
        All borrowed proceeds support the fixed regular-consumption/cash plan.
        """
        window = max(1, min(self.horizon, self.experiment["shock_months"]))
        unfinanced = self.balances(path, 0)[:window]
        if min(unfinanced) >= cash_floor:
            return 0
        limit, fee = self.offer["limit_cents"], self.offer["fee_cents"]
        if limit <= fee:
            return 0
        principal = max(fee + 1, max(cash_floor - balance + fee for balance in unfinanced))
        while principal <= limit:
            gap = max([0] + [cash_floor - value for value in self.balances(path, principal)[:window]])
            if gap == 0:
                return principal
            principal += gap
        return limit

    def plan(self, shock_cap: int, recovery_cap: int, cash_floor: int, allow_loan: bool) -> tuple[list[int], int, bool]:
        shocked = self.horizon if self.experiment["recovery_type"] == "none" else self.experiment["shock_months"]

        def path_for(shock: int, recovered: int) -> list[int]:
            return [shock if month < shocked else recovered for month in range(self.horizon)]

        def principal_for(path: list[int]) -> int | None:
            if allow_loan:
                return self.minimal_loan(path, cash_floor)
            return 0 if min(self.balances(path, 0)) >= cash_floor else None

        zero_path = [0] * self.horizon
        if principal_for(zero_path) is None:
            # Necessary spending and existing contracts may already be impossible.
            # Keep that explicit conditional case; never manufacture cash or loan.
            return zero_path, 0, False
        full_path = path_for(shock_cap, recovery_cap)
        full_principal = principal_for(full_path)
        if full_principal is not None:
            return full_path, full_principal, True

        def maximum(cap: int, build) -> int:
            lower, upper = 0, cap
            while lower < upper:
                middle = (lower + upper + 1) // 2
                if principal_for(build(middle)) is not None:
                    lower = middle
                else:
                    upper = middle - 1
            return lower

        shock_level = maximum(shock_cap, lambda value: path_for(value, 0))
        recovery_level = maximum(recovery_cap, lambda value: path_for(shock_level, value)) if shocked < self.horizon else 0
        final_path = path_for(shock_level, recovery_level)
        principal = principal_for(final_path)
        if principal is None:
            raise ArithmeticError("budget search produced an infeasible final candidate")
        return final_path, principal, True


def _build_future_feasible_options(scenario: dict, design: dict) -> list[dict]:
    household, offer = scenario["household"], scenario["experiment"]["loan_offer"]
    budget = _Budget(scenario)
    usual = household["adjustable_spending_cents"]
    initial_cash = household["liquid_cash_cents"]
    goals = [
        ("C0", "降低可调消费并保留现金缓冲", "Reduce adjustable spending and retain cash", usual * design["conserve_shock_adjustable_ratio_bps"] // 10_000, design["conserve_cash_floor_ratio_bps"], False),
        ("C1", "用现金缓冲平滑消费", "Smooth consumption with the cash buffer", usual, design["smooth_cash_floor_ratio_bps"], False),
    ]
    if scenario["experiment"]["credit_available"] and offer["approved"] and offer["limit_cents"] > 0:
        goals.extend([
            ("B0", "以最小桥接借款平滑消费", "Smooth consumption with a minimal bridge loan", usual, design["smooth_cash_floor_ratio_bps"], True),
            ("B1", "借款平滑消费并保留期初现金", "Smooth consumption with borrowing and retain opening cash", usual, design["loan_preserve_cash_floor_ratio_bps"], True),
        ])
    options, seen = [], set()
    for option_id, label_zh, label_en, shock_cap, floor_bps, allow_loan in goals:
        floor = initial_cash * floor_bps // 10_000
        path, principal, planned_feasible = budget.plan(shock_cap, usual, floor, allow_loan)
        if allow_loan and principal == 0:
            continue
        identity = (tuple(path), principal)
        if identity in seen:
            continue
        seen.add(identity)
        quote = budget.quote(principal)
        option = _temporary_option(path, principal, offer)
        option.update({
            "option_id": option_id, "label_zh": label_zh, "label_en": label_en,
            "loan_last_payment_cents": quote["last_payment_cents"],
            "loan_total_repayment_cents": quote["total_repayment_cents"],
            "budget_design": {
                "target_cash_floor_cents": floor,
                "target_shock_adjustable_cap_cents": shock_cap,
                "target_recovery_adjustable_cap_cents": usual,
                "plan_status": "budget_feasible" if planned_feasible else "mandatory_budget_shortfall_retained",
                "algorithm": "dated_engine_dues_and_quote_lower_bound_then_simulate",
                "menu_mode": "future_feasible_sensitivity",
            },
        })
        trial = deepcopy(scenario)
        trial["options"] = [option]
        result = simulate(trial, option_id)
        if planned_feasible and not result["plan_feasible"]:
            raise ArithmeticError(f"engine rejected budgeted plan {scenario['scenario_id']}:{option_id}")
        option["planned_savings_use_cents"] = result["summary"]["savings_use_cents"]
        option["budget_design"]["target_cash_floor_feasible"] = planned_feasible
        if not planned_feasible and result["plan_feasible"]:
            option["budget_design"]["plan_status"] = "cash_buffer_target_unreachable_retained"
            option["label_zh"] = "削减全部可调消费以支付必要支出与旧债"
            option["label_en"] = "Cut all adjustable spending to pay essential spending and old debt"
        elif not result["plan_feasible"]:
            option["label_zh"] = "必要消费优先并削减全部可调消费，现金不足可能形成缺口"
            option["label_en"] = "Prioritize essentials and cut all adjustable spending; insufficient cash can cause shortfalls"
        option["budget_design"]["minimum_projected_cash_cents"] = min(budget.balances(path, principal))
        options.append(option)
    if not options:
        raise ArithmeticError("scenario has no non-borrowing fallback")
    return options


def _build_structural_options(scenario: dict, design: dict) -> list[dict]:
    """Give the model safe, smoothing and borrowing/repayment-pressure choices.

    Only the conservative reference is deliberately budgeted across the horizon.
    Other plans are constrained by current funds and approval, not by future
    consumption or debt affordability. Their future gaps are retained.
    """
    household, experiment = scenario["household"], scenario["experiment"]
    offer = experiment["loan_offer"]
    budget = _Budget(scenario)
    usual, opening_cash = household["adjustable_spending_cents"], household["liquid_cash_cents"]
    options, identities = [], set()

    def add(option_id: str, label_zh: str, label_en: str, path: list[int], principal: int,
            purpose: str,
            cash_floor: int = 0, reference_goal_feasible: bool | None = None) -> None:
        identity = (tuple(path), principal)
        if identity in identities:
            return
        identities.add(identity)
        quote = budget.quote(principal)
        net = quote["net_disbursement_cents"]
        option = _temporary_option(path, principal, offer)
        option.update({
            "option_id": option_id, "label_zh": label_zh, "label_en": label_en,
            "loan_last_payment_cents": quote["last_payment_cents"],
            "loan_total_repayment_cents": quote["total_repayment_cents"],
            "borrowing_purpose": {
                "kind": purpose,
                "regular_consumption_cash_buffer_cents": net,
            },
            "budget_design": {
                "menu_mode": "structural_choice_menu", "target_cash_floor_cents": cash_floor,
                "cash_floor_scope": "full_horizon_reference" if option_id == "C0" else "initial_shock_goal_only",
                "algorithm": "current_budget_and_approved_credit_then_fixed_path_execution",
                "full_horizon_screened": option_id == "C0",
                "minimum_projected_cash_cents": min(budget.balances(path, principal)),
            },
        })
        trial = deepcopy(scenario)
        trial["options"] = [option]
        result = simulate(trial, option_id)
        if not result["structural_plan_feasible"]:
            raise ArithmeticError(f"default menu contains structurally illegal plan: {scenario['scenario_id']}:{option_id}")
        option["planned_savings_use_cents"] = result["summary"]["savings_use_cents"]
        option["budget_design"]["plan_status"] = "budget_feasible" if result["plan_feasible"] else "structurally_legal_liquidity_shortfall_retained"
        if reference_goal_feasible is not None:
            option["budget_design"]["target_cash_floor_feasible"] = reference_goal_feasible
            if not reference_goal_feasible and result["plan_feasible"]:
                option["budget_design"]["plan_status"] = "cash_buffer_target_unreachable_retained"
                option["label_zh"] = "削减全部可调消费以支付必要支出与旧债"
                option["label_en"] = "Cut all adjustable spending to pay essential spending and old debt"
            elif not result["plan_feasible"]:
                option["label_zh"] = "必要消费优先并削减全部可调消费，现金不足可能形成缺口"
                option["label_en"] = "Prioritize essentials and cut all adjustable spending; insufficient cash can cause shortfalls"
        options.append(option)

    # A safe reference is one available choice, not a feasibility filter for the
    # other choices. Necessary-spending failures remain possible at the boundary.
    floor = opening_cash * design["conserve_cash_floor_ratio_bps"] // 10_000
    safe_path, _, safe_goal = budget.plan(
        usual * design["conserve_shock_adjustable_ratio_bps"] // 10_000,
        usual, floor, False,
    )
    add("C0", "保守消费并尽量保留现金缓冲", "Conservative consumption and cash-buffer retention",
        safe_path, 0, "no_borrowing_safe_reference", cash_floor=floor, reference_goal_feasible=safe_goal)

    regular_path = [usual] * budget.horizon
    regular_path[0] = min(usual, max(0, budget.base_balances[0]))
    add("C1", "维持常规消费目标并动用现金缓冲", "Maintain regular-consumption targets using the cash buffer",
        regular_path, 0, "no_borrowing_regular_consumption")

    if experiment["credit_available"] and offer["approved"] and offer["limit_cents"] > offer["fee_cents"]:
        for option_id, shock_ratio_bps, floor_bps, label_zh, label_en in (
            ("B0", design["bridge_shock_adjustable_ratio_bps"], design["smooth_cash_floor_ratio_bps"], "部分借款缓冲冲击并降低冲击期可调消费，之后维持原消费目标", "Use a partial bridge with lower shock-period adjustable spending, then retain original-consumption targets"),
            ("B1", 10_000, design["loan_preserve_cash_floor_ratio_bps"], "借款维持原消费目标并以冲击期保留现金为目标", "Borrow to retain original-consumption targets and aim to preserve opening cash during the initial shock"),
        ):
            cash_floor = opening_cash * floor_bps // 10_000
            shock_end = min(experiment["shock_months"], budget.horizon)
            shock_target = usual * shock_ratio_bps // 10_000
            path = [shock_target if month < shock_end else usual for month in range(budget.horizon)]
            principal = budget.shock_window_loan(path, cash_floor)
            if principal == 0:
                continue
            path[0] = min(path[0], max(0, budget.base_balances[0] + budget.quote(principal)["net_disbursement_cents"]))
            add(option_id, label_zh, label_en, path, principal, "regular_consumption_and_cash_buffer", cash_floor=cash_floor)
    return options


def _build_options(scenario: dict, design: dict) -> list[dict]:
    if design["menu_mode"] == "future_feasible_sensitivity":
        return _build_future_feasible_options(scenario, design)
    return _build_structural_options(scenario, design)


def _requote_fixed_cost_menu(scenario: dict, reference_options: list[dict], reference_rate: int) -> list[dict]:
    """Change price and its cash consequences without changing the action menu."""
    budget = _Budget(scenario)
    offer = scenario["experiment"]["loan_offer"]
    options = []
    for reference in reference_options:
        option = deepcopy(reference)
        principal = option["new_borrow_cents"]
        path = option["adjustable_spending_path_cents"]
        quote = budget.quote(principal)
        option["loan_payment_cents"] = quote["monthly_payment_cents"]
        option["loan_last_payment_cents"] = quote["last_payment_cents"]
        option["loan_total_repayment_cents"] = quote["total_repayment_cents"]
        balances = budget.balances(path, principal)
        design = option["budget_design"]
        design["cost_pair_menu_reference_annual_rate_bps"] = reference_rate
        design["minimum_projected_cash_cents"] = min(balances)
        trial = deepcopy(scenario)
        trial["options"] = [option]
        result = simulate(trial, option["option_id"])
        if not result["structural_plan_feasible"]:
            raise ArithmeticError("requote of a fixed cost menu changed structural legality")
        option["planned_savings_use_cents"] = result["summary"]["savings_use_cents"]
        if design["menu_mode"] == "future_feasible_sensitivity":
            if principal and not result["plan_feasible"]:
                raise ArithmeticError("lower/equal cost invalidated the feasible common-reference plan")
            floor_ok = result["plan_feasible"] and min(balances) >= design["target_cash_floor_cents"]
            design["target_cash_floor_feasible"] = floor_ok
            design["plan_status"] = (
                "budget_feasible" if floor_ok else
                "cash_buffer_target_unreachable_retained" if result["plan_feasible"] else
                "mandatory_budget_shortfall_retained"
            )
        else:
            design["plan_status"] = "budget_feasible" if result["plan_feasible"] else "structurally_legal_liquidity_shortfall_retained"
            if option["option_id"] == "C0":
                floor_ok = result["plan_feasible"] and min(balances) >= design["target_cash_floor_cents"]
                design["target_cash_floor_feasible"] = floor_ok
                if not floor_ok and result["plan_feasible"]:
                    design["plan_status"] = "cash_buffer_target_unreachable_retained"
        options.append(option)
    return options


def _money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def _path_text(path: list[int], language: str) -> str:
    groups = []
    start = 0
    for end in range(1, len(path) + 1):
        if end == len(path) or path[end] != path[start]:
            months = f"m{start}" if end - 1 == start else f"m{start}–m{end - 1}"
            suffix = "元/月" if language == "zh" else " CNY/month"
            groups.append(f"{months}: {_money(path[start])}{suffix}")
            start = end
    return "; ".join(groups)


def build_model_input(scenario: dict, language: str = "zh") -> dict:
    """Construct the Laya-compatible, economic-state/choice-only model payload."""
    if language not in {"zh", "en"}:
        raise ValueError("language must be zh or en")
    household, experiment = scenario["household"], scenario["experiment"]
    offer = experiment["loan_offer"]
    horizon = experiment["horizon_months"]
    income = household["monthly_income_cents"]
    shocked_income = (income * (10_000 - experiment["income_drop_bps"]) + 5_000) // 10_000
    last_due = offer["first_due_month"] + offer["term_months"] - 1
    zh = language == "zh"
    if experiment["recovery_type"] == "full":
        shock_end = experiment["shock_months"] - 1
        shock_description = (
            f"m0–m{shock_end} 月收入 {_money(shocked_income)} 元；从 m{experiment['shock_months']} 起恢复 {_money(income)} 元/月，并持续至 m{horizon - 1}。" if zh else
            f"Income is {_money(shocked_income)} CNY/month in m0–m{shock_end}; it returns to {_money(income)} CNY/month from m{experiment['shock_months']} through m{horizon - 1}."
        )
        if experiment["shock_months"] == 0:
            shock_description = f"从 m0 起月收入 {_money(income)} 元，无收入冲击。" if zh else f"Income remains {_money(income)} CNY/month from m0; no income shock."
    else:
        shock_description = (
            f"收入永久下降 {experiment['income_drop_bps'] / 100:g}%；m0–m{horizon - 1} 月收入均为 {_money(shocked_income)} 元，已知不会恢复。" if zh else
            f"Income falls permanently by {experiment['income_drop_bps'] / 100:g}%; it is {_money(shocked_income)} CNY/month throughout m0–m{horizon - 1}, with no recovery."
        )
    old_debts = []
    for debt in household["existing_debts"]:
        if debt["principal_cents"] == 0 and not debt.get("opening_arrears"):
            continue
        first = debt.get("first_due_month", 0)
        final = first + debt["term_months"] - 1
        text = (
            f"期初本金 {_money(debt['principal_cents'])} 元，年利率 {debt['annual_rate_bps'] / 100:g}%，m{first}–m{final} 合同月供 {_money(debt['monthly_payment_cents'])} 元，末期结清剩余本息。" if zh else
            f"Opening principal {_money(debt['principal_cents'])} CNY; annual rate {debt['annual_rate_bps'] / 100:g}%; contractual payment {_money(debt['monthly_payment_cents'])} CNY/month in m{first}–m{final}, with remaining principal and interest settled in the final month."
        )
        if debt.get("opening_arrears"):
            dues = "; ".join(f"{row['due_date']}: {_money(row.get('principal_cents', 0) + row.get('interest_cents', 0))}" for row in debt["opening_arrears"])
            text += f" 已到期未付（日期:元）：{dues}。" if zh else f" Opening unpaid dues (date:CNY): {dues}."
        old_debts.append(text)
    credit_available = experiment["credit_available"] and offer["approved"]
    credit_status = ("可得，已批准" if credit_available else "不可得，不可新增借款") if zh else ("Available and approved" if credit_available else "Unavailable; no new borrowing")
    state = {
        "currency": "CNY",
        "household_persona": _public_persona(household, language),
        "start_and_horizon": f"{experiment['start_date']}; m0–m{horizon - 1}; " + (f"新贷合同末期 m{last_due}，至少观察其后三个月。" if zh else f"New-loan maturity m{last_due}; at least three subsequent months are observed."),
        "household_budget": {
            "income_before_shock_cny_per_month": _money(income),
            "cash_available_now_cny": _money(household["liquid_cash_cents"]),
            "essential_cny_per_month": _money(household["essential_spending_cents"]),
            "usual_adjustable_cny_per_month": _money(household["adjustable_spending_cents"]),
        },
        "income_and_recovery": shock_description,
        "old_debt_contracts": old_debts if old_debts else ("无旧债" if zh else "No existing debt"),
        "credit_offer": {
            "status": credit_status,
            "limit_cny": _money(offer["limit_cents"]),
            "annual_rate_percent": f"{offer['annual_rate_bps'] / 100:g}",
            "term_months": offer["term_months"],
            "first_due_month": offer["first_due_month"],
            "fee_cny_withheld_at_m0": _money(offer["fee_cents"]),
        },
        "cash_and_payment_rules": (
            f"每月收入先到账；新借款仅在m0到账并扣手续费；现金不可透支。支付顺序：必要消费、到期债务、可调消费。无新增自动授信或资产变现。消费不足会形成缺口；未付债务保留欠款，超过{experiment['default_dpd_days']}天且达到{_money(experiment['materiality_cents'])}元会触发历史违约。现金动用计划是期初现金减最低月末现金（下限0、上限期初现金），不是额外收入；以后不再重新选择。" if zh else
            f"Monthly income arrives first. The selected loan is disbursed only in m0 with its fee withheld. Cash cannot be overdrawn. Pay essential spending, then due debt, then adjustable spending. No automatic credit or asset sale. Unfunded consumption becomes a shortfall; unpaid debt remains in arrears, and at least {_money(experiment['materiality_cents'])} CNY overdue for more than {experiment['default_dpd_days']} days triggers historical default. Planned cash-buffer use is opening cash minus the lowest month-end cash, bounded between zero and opening cash; it is not extra income. The choice is never revised."
        ),
    }
    if household.get("provenance", {}).get("record_type") == "persona_with_assigned_financial_scenario":
        state["financial_scenario_notice"] = (
            "画像描述保留历史背景；下面的收入、现金、消费和旧债合同是本实验给定的当前场景，请按这些条件选择。" if zh else
            "The persona describes historical background. The income, cash, consumption and old debt contracts below are assigned current experimental conditions; choose under these conditions."
        )
    if "noncash_assets_cents" in household:
        state["household_budget"]["noncash_assets_inaccessible_during_horizon_cny"] = _money(household["noncash_assets_cents"])
    criteria = {}
    for option in scenario["options"]:
        principal = option["new_borrow_cents"]
        quote = quote_loan(principal, offer["annual_rate_bps"], offer["term_months"], offer["fee_cents"] if principal else 0)
        path = _path_text(option["adjustable_spending_path_cents"], language)
        if zh:
            text = f"{option['label_zh']}。可调消费路径 [{path}]；新借款 {_money(principal)} 元；期初现金最大净动用计划 {_money(option['planned_savings_use_cents'])} 元；新贷合同月供 {_money(option['loan_payment_cents'])} 元"
            if principal:
                text += f"（首期m{offer['first_due_month']}，末期m{last_due}为{_money(quote['last_payment_cents'])}元，总偿还{_money(quote['total_repayment_cents'])}元）"
        else:
            text = f"{option['label_en']}. Adjustable-spending path [{path}]; new borrowing {_money(principal)} CNY; planned maximum net opening-cash use {_money(option['planned_savings_use_cents'])} CNY; new-loan contractual monthly payment {_money(option['loan_payment_cents'])} CNY"
            if principal:
                text += f" (first due m{offer['first_due_month']}; final m{last_due} payment {_money(quote['last_payment_cents'])} CNY; total repayment {_money(quote['total_repayment_cents'])} CNY)"
        purpose = option.get("borrowing_purpose", {})
        if principal and purpose.get("regular_consumption_cash_buffer_cents", 0):
            buffer = purpose["regular_consumption_cash_buffer_cents"]
            text += (
                f"；净借款{_money(buffer)}元作为支持所列消费路径的现金缓冲，不另重复计入消费" if zh else
                f"; {_money(buffer)} CNY of net borrowing supports the listed path as a cash buffer and is not counted again as consumption"
            )
        criteria[option["option_id"]] = text + "."
    instructions = (
        "所有数值都是本实验给定条件。现在只选一次完整联合方案：可调消费路径、现金动用、新借款和月供不可拆开另选。所列为计划，不保证以后足额支付；请结合已知收入、消费需要和还款负担选择。必要消费按给定目标执行，现金不足会导致消费缺口或债务欠付。只返回一个列出的option_id；以后按其固定路径执行，不再征询选择。" if zh else
        "All numbers are given experimental conditions. Choose one complete joint plan once: adjustable consumption, cash-buffer use, new borrowing and repayment cannot be selected separately. These are plans, with no guarantee of later full payment; consider known income, consumption needs and repayment burdens. Essential spending follows its stated target; insufficient cash can cause consumption shortfalls or unpaid debt. Return exactly one listed option_id. Its fixed path is then executed without another choice."
    )
    return {"state": state, "questions": {"action": {"type": "choice", "instructions": instructions, "criteria": criteria}}}


def _expectation(family: str, config: dict) -> dict:
    common = [
        "The paired household and all untested economic and execution conditions are identical.",
        "The model understands the known income recovery, loan conditions and fixed joint plans.",
        "Preferences are held fixed, and increased resources are not dominated by a desire to rebuild cash buffers.",
        "The tested constraint binds; corner cases may show zero change.",
    ]
    target, direction = "delta_consumption_shock_cents", "nonnegative"
    if family == "credit_access":
        common.append("Credit increases affordable options and future repayment can be supported; this is not a guarantee about every observed choice.")
    elif family == "borrowing_cost":
        spec = config["theory_pairs"][family]
        direction = "nonnegative" if spec["intervention_annual_rate_bps"] <= spec["baseline_annual_rate_bps"] else "nonpositive"
        common.append("Only the annual borrowing rate changes; borrowing is a relevant margin. Discrete menu changes and income/substitution effects can weaken the sign prediction.")
    elif family == "liquidity":
        spec = config["theory_pairs"][family]
        direction = "nonnegative" if spec["intervention_liquid_share_bps"] >= spec["baseline_liquid_share_bps"] else "nonpositive"
        common.append("Total assets are held fixed; noncash assets are unavailable for sale or collateral during the horizon. No asset return changes.")
    else:
        target, direction = "delta_new_borrow_cents", None
        common.append("Longer or persistent shocks change both near-term financing need and future repayment capacity; borrowing can rise, fall or stay zero.")
    return {
        "conditioning": common,
        "metrics": [{"metric": target, "expected_direction": direction}],
        "interpretation": "conditional_theory_diagnostic_not_model_accuracy_or_empirical_causal_estimate",
    }


def generate_scenarios(households: list[dict], config: dict | None = None) -> list[dict]:
    """Build matched main pairs plus independent, conditionally interpreted pairs.

    A config may partially override the documented defaults. Monetary values in
    households must already be explicit integer-cent observed or assigned values;
    bracket parsing and financial overlays belong to the population layer.
    """
    if not isinstance(households, list):
        raise ValueError("households must be a list")
    if config is not None and not isinstance(config, dict):
        raise ValueError("config must be a dictionary or None")
    settings = _merge(load_default_config(), config or {})
    _validate_config(settings)
    seen_ids = set()
    scenarios = []
    families = [_MAIN_FAMILY] + [family for family in _THEORY_FAMILIES if settings["theory_pairs"][family]["enabled"]]
    for original in households:
        _validate_household(original)
        household_id = original["household_id"]
        if household_id in seen_ids:
            raise ValueError("household_id values must be unique")
        seen_ids.add(household_id)
        omitted_pairs = []
        if "noncash_assets_cents" not in original and original["provenance"].get("record_type") != "synthetic_test" and "liquidity" in families:
            omitted_pairs.append({
                "pair_family": "liquidity",
                "reason": "noncash_assets_missing_for_non_synthetic_household",
                "resolution": "provide_exact_or_explicitly_assigned_noncash_assets_before_generating_liquidity_pair",
            })
        for family in families:
            if family == "liquidity" and omitted_pairs:
                continue
            expectation = _expectation(family, settings)
            pair_id = f"{household_id}.{family}"
            pair_scenarios = []
            for variant in ("baseline", "intervention"):
                household = deepcopy(original)
                experiment = deepcopy(settings["experiment"])
                experiment["credit_available"] = variant == "intervention" if family == _MAIN_FAMILY else True
                intervention = variant == "intervention"
                if family == "borrowing_cost":
                    spec = settings["theory_pairs"][family]
                    experiment["loan_offer"]["annual_rate_bps"] = spec["intervention_annual_rate_bps" if intervention else "baseline_annual_rate_bps"]
                elif family == "liquidity":
                    spec = settings["theory_pairs"][family]
                    total = original["liquid_cash_cents"] + original.get("noncash_assets_cents", 0)
                    share = spec["intervention_liquid_share_bps" if intervention else "baseline_liquid_share_bps"]
                    household["liquid_cash_cents"] = total * share // 10_000
                    household["noncash_assets_cents"] = total - household["liquid_cash_cents"]
                    household["provenance"]["liquidity_scenario_overlay"] = {
                        "record_type": "scenario_assigned", "total_assets_cents": total,
                        "total_definition": "explicit_cash_plus_explicit_noncash_or_assigned_zero_if_noncash_missing",
                        "noncash_missing_in_original": "noncash_assets_cents" not in original,
                        "liquid_share_bps": share,
                        "fields_assigned": ["liquid_cash_cents", "noncash_assets_cents"],
                    }
                elif family == "shock_duration":
                    spec = settings["theory_pairs"][family]
                    experiment["shock_months"] = spec["intervention_shock_months" if intervention else "baseline_shock_months"]
                    experiment["recovery_type"] = "full"
                elif family == "shock_persistence":
                    spec = settings["theory_pairs"][family]
                    experiment["recovery_type"] = spec["intervention_recovery_type" if intervention else "baseline_recovery_type"]
                scenario = {
                    "schema_version": SCHEMA_VERSION,
                    "scenario_id": f"{pair_id}.{variant}", "pair_id": pair_id,
                    "pair_family": family, "variant": variant,
                    "household": household, "experiment": experiment,
                    "theory_expectation": deepcopy(expectation),
                    "theory_target": expectation["metrics"][0]["metric"],
                    "expected_direction": expectation["metrics"][0]["expected_direction"],
                    "provenance": {
                        "record_type": "synthetic_test" if original["provenance"].get("record_type") == "synthetic_test" else "grounded_with_explicit_financial_overlay",
                        "scenario_conditions": "assigned_experimental_conditions",
                        "contract_kind": "experimental_condition_not_market_quote",
                        "options_kind": "experimental_joint_menu_not_observed_choices",
                        "menu_mode": settings["option_design"]["menu_mode"],
                        "omitted_theory_pairs": deepcopy(omitted_pairs),
                    },
                }
                pair_scenarios.append(scenario)
            # Cover the new consumer-loan term (and any longer configured shock)
            # in both members. Old mortgage lifetimes do not extend this window.
            # Equal horizons prevent an untested follow-up-window difference.
            horizon = max(_required_horizon(item["household"], item["experiment"]) for item in pair_scenarios)
            common_cost_options, common_reference_rate = None, None
            if family == "borrowing_cost":
                cost_spec = settings["theory_pairs"][family]
                common_reference_rate = max(cost_spec["baseline_annual_rate_bps"], cost_spec["intervention_annual_rate_bps"])
                reference = deepcopy(pair_scenarios[0])
                reference["experiment"]["horizon_months"] = horizon
                reference["experiment"]["loan_offer"]["annual_rate_bps"] = common_reference_rate
                common_cost_options = _build_options(reference, settings["option_design"])
            for scenario in pair_scenarios:
                scenario["experiment"]["horizon_months"] = horizon
                if family == "borrowing_cost":
                    scenario["options"] = _requote_fixed_cost_menu(scenario, common_cost_options, common_reference_rate)
                    scenario["provenance"]["borrowing_cost_menu_construction"] = {
                        "reference_annual_rate_bps": common_reference_rate,
                        "principal_and_consumption_paths_fixed": True,
                        "price_only_matched_actions": True,
                    }
                else:
                    scenario["options"] = _build_options(scenario, settings["option_design"])
                scenario["model_input"] = build_model_input(scenario, settings["language"])
                scenarios.append(scenario)
    return scenarios
