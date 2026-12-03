"""Deterministic integer-cent accounting for a single, fixed household choice.

The engine computes a conditional path; it does not make household choices or
estimate population behavior. Public inputs and outputs are plain dictionaries.
"""

from __future__ import annotations

from calendar import monthrange
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP, localcontext
from functools import lru_cache
from typing import Any


SCHEMA_VERSION = "consumer_credit_oneshot_v1"
OUTCOME_KIND = "rule_computed_conditional_outcome"


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be integer cents/units, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _iso_date(value: Any, name: str) -> date:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO calendar date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an ISO calendar date") from error
    if parsed.isoformat() != value:
        raise ValueError(f"{name} must be YYYY-MM-DD")
    return parsed


def _add_months(start: date, offset: int) -> date:
    ordinal = start.year * 12 + start.month - 1 + offset
    year, month_zero = divmod(ordinal, 12)
    month = month_zero + 1
    return date(year, month, min(start.day, monthrange(year, month)[1]))


def _interest(principal: int, annual_rate_bps: int) -> int:
    """Round monthly contractual interest half up to an integer cent."""
    return (principal * annual_rate_bps + 60_000) // 120_000


@lru_cache(maxsize=4096)
def _scheduled_flows(
    principal: int, annual_rate_bps: int, term_months: int, monthly_payment: int
) -> tuple[tuple[int, int], ...]:
    remaining = principal
    result = []
    for period in range(term_months):
        interest = _interest(remaining, annual_rate_bps)
        if period == term_months - 1:
            principal_due = remaining
        else:
            if monthly_payment < interest:
                raise ValueError("monthly_payment_cents does not cover scheduled interest")
            principal_due = min(remaining, monthly_payment - interest)
        result.append((principal_due, interest))
        remaining -= principal_due
    return tuple(result)


@lru_cache(maxsize=4096)
def _quote_values(principal: int, rate: int, term: int) -> tuple[int, tuple[tuple[int, int], ...]]:
    if principal == 0:
        payment = 0
    else:
        with localcontext() as context:
            context.prec = max(60, len(str(principal)) + len(str(rate)) + 40)
            if rate == 0:
                unrounded = Decimal(principal) / Decimal(term)
            else:
                monthly_rate = Decimal(rate) / Decimal(120_000)
                unrounded = (
                    Decimal(principal) * monthly_rate
                    / (Decimal(1) - (Decimal(1) + monthly_rate) ** (-term))
                )
            payment = int(unrounded.to_integral_value(rounding=ROUND_HALF_UP))
    return payment, _scheduled_flows(principal, rate, term, payment)


def quote_loan(
    principal_cents: int,
    annual_rate_bps: int,
    term_months: int,
    fee_cents: int = 0,
) -> dict[str, Any]:
    """Quote an amortizing contract with exact-cent final settlement.

    The fee is withheld from principal at disbursement and is not capitalized.
    A zero-principal quote therefore requires a zero fee. The returned schedule
    always contains exactly ``term_months`` entries, including any trailing zero
    entries caused by cent rounding and early scheduled payoff.
    """
    principal = _integer(principal_cents, "principal_cents")
    rate = _integer(annual_rate_bps, "annual_rate_bps")
    term = _integer(term_months, "term_months", 1)
    fee = _integer(fee_cents, "fee_cents")
    if fee > principal:
        raise ValueError("fee_cents cannot exceed principal_cents")
    payment, schedule = _quote_values(principal, rate, term)
    totals = [principal_due + interest for principal_due, interest in schedule]
    return {
        "principal_cents": principal,
        "annual_rate_bps": rate,
        "term_months": term,
        "fee_cents": fee,
        "monthly_payment_cents": payment,
        "last_payment_cents": totals[-1],
        "total_repayment_cents": sum(totals),
        "net_disbursement_cents": principal - fee,
        "payment_schedule_cents": totals,
        "principal_schedule_cents": [row[0] for row in schedule],
        "interest_schedule_cents": [row[1] for row in schedule],
    }


@dataclass
class _Due:
    due_date: date
    principal: int
    interest: int

    @property
    def total(self) -> int:
        return self.principal + self.interest


@dataclass
class _Debt:
    debt_id: str
    cohort: str
    principal: int
    annual_rate_bps: int
    monthly_payment: int
    first_due_month: int
    schedule: tuple[tuple[int, int], ...]
    dues: list[_Due] = field(default_factory=list)
    default_event: dict[str, Any] | None = None

    @property
    def interest(self) -> int:
        return sum(due.interest for due in self.dues)

    @property
    def arrears(self) -> int:
        return sum(due.total for due in self.dues)

    @property
    def balance(self) -> int:
        return self.principal + self.interest

    @property
    def maturity_month(self) -> int:
        return self.first_due_month + len(self.schedule) - 1


def _old_debts(household: dict[str, Any], start: date) -> list[_Debt]:
    contracts = household.get("existing_debts", [])
    if not isinstance(contracts, list):
        raise ValueError("existing_debts must be a list")
    debts = []
    seen = set()
    for contract in contracts:
        if not isinstance(contract, dict):
            raise ValueError("each existing debt must be a dictionary")
        debt_id = _text(contract.get("debt_id"), "debt_id")
        if debt_id in seen:
            raise ValueError("existing debt_id values must be unique")
        seen.add(debt_id)
        principal = _integer(contract.get("principal_cents"), "old principal_cents")
        rate = _integer(contract.get("annual_rate_bps"), "old annual_rate_bps")
        term = _integer(contract.get("term_months"), "old term_months", 1)
        payment = _integer(contract.get("monthly_payment_cents"), "old monthly_payment_cents")
        first_due = _integer(contract.get("first_due_month", 0), "old first_due_month")
        if any(key.startswith("opening_arrears_") for key in contract):
            raise ValueError("opening arrears require explicitly dated opening_arrears rows")
        arrears_input = contract.get("opening_arrears", [])
        if not isinstance(arrears_input, list):
            raise ValueError("opening_arrears must be a list of explicitly dated dues")
        arrears = []
        for due in arrears_input:
            if not isinstance(due, dict):
                raise ValueError("opening_arrears rows must be dictionaries")
            due_date = _iso_date(due.get("due_date"), "opening arrears due_date")
            if due_date > start:
                raise ValueError("opening arrears cannot be dated after start_date")
            arrears.append(_Due(
                due_date,
                _integer(due.get("principal_cents", 0), "opening arrears principal_cents"),
                _integer(due.get("interest_cents", 0), "opening arrears interest_cents"),
            ))
        overdue_principal = sum(due.principal for due in arrears)
        if overdue_principal > principal:
            raise ValueError("opening arrears principal is included in, and cannot exceed, principal_cents")
        schedule = _scheduled_flows(principal - overdue_principal, rate, term, payment)
        debts.append(_Debt(debt_id, "old", principal, rate, payment, first_due, schedule, arrears))
    return debts


def _total(debts: list[_Debt], attribute: str, cohort: str | None = None) -> int:
    return sum(getattr(debt, attribute) for debt in debts if cohort is None or debt.cohort == cohort)


def _default_events(
    debts: list[_Debt], until: date, start: date, dpd_days: int,
    materiality: int, lgd: Decimal,
) -> None:
    for debt in debts:
        if debt.default_event is not None:
            continue
        dated_dues = sorted(
            (due for due in debt.dues if due.total > 0),
            key=lambda due: due.due_date,
        )
        aged_total = 0
        for due in dated_dues:
            threshold = due.due_date + timedelta(days=dpd_days + 1)
            if threshold > until:
                break
            aged_total += due.total
            if aged_total >= materiality:
                # A dated opening arrear can show the threshold is already
                # exceeded, but its historical EAD is not identified by input.
                event_date = max(start, threshold)
                ead = debt.balance
                loss = int((Decimal(ead) * lgd).to_integral_value(rounding=ROUND_HALF_UP))
                debt.default_event = {
                    "debt_id": debt.debt_id,
                    "cohort": debt.cohort,
                    "first_default_date": event_date.isoformat(),
                    "threshold_date": threshold.isoformat(),
                    "opening_default": threshold < start,
                    "ead_measurement_date": event_date.isoformat(),
                    "ead_cents": ead,
                    "loss_cents": loss,
                }
                break


def _repay(debts: list[_Debt], cash: int) -> tuple[int, dict[str, int]]:
    paid = {f"{cohort}_{part}": 0 for cohort in ("old", "new") for part in ("principal", "interest")}
    active = sorted(
        ((due, debt) for debt in debts for due in debt.dues if due.total),
        key=lambda item: (item[0].due_date, item[1].debt_id),
    )
    for due, debt in active:
        interest_paid = min(cash, due.interest)
        cash -= interest_paid
        due.interest -= interest_paid
        paid[f"{debt.cohort}_interest"] += interest_paid
        principal_paid = min(cash, due.principal)
        cash -= principal_paid
        due.principal -= principal_paid
        debt.principal -= principal_paid
        paid[f"{debt.cohort}_principal"] += principal_paid
        if cash == 0:
            break
    return cash, paid


def _facility_snapshot(debt: _Debt, end: date) -> dict[str, Any]:
    active = sorted((due for due in debt.dues if due.total), key=lambda due: due.due_date)
    return {
        "debt_id": debt.debt_id,
        "cohort": debt.cohort,
        "maturity_month": debt.maturity_month,
        "closing_principal_cents": debt.principal,
        "closing_interest_cents": debt.interest,
        "closing_debt_cents": debt.balance,
        "arrears_cents": debt.arrears,
        "oldest_dpd_days": max([0] + [(end - due.due_date).days for due in active]),
        "historical_default": debt.default_event is not None,
        "first_default_date": debt.default_event["first_default_date"] if debt.default_event else None,
        "default_ead_cents": debt.default_event["ead_cents"] if debt.default_event else None,
        "unpaid_dues": [
            {"due_date": due.due_date.isoformat(), "principal_cents": due.principal,
             "interest_cents": due.interest, "dpd_days": (end - due.due_date).days}
            for due in active
        ],
    }


def simulate(scenario: dict[str, Any], option_id: str) -> dict[str, Any]:
    """Execute one option once, without reoptimizing its consumption path.

    Malformed scenario accounting data raise ValueError. A structurally illegal
    chosen borrowing plan is retained, its draw is limited to authorized credit,
    and both original intent and restrictions are returned. Liquidity shortages
    remain valid conditional outcomes and have a separate violation kind.
    """
    if not isinstance(scenario, dict):
        raise ValueError("scenario must be a dictionary")
    spec = deepcopy(scenario)
    if spec.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    metadata = {key: _text(spec.get(key), key) for key in ("scenario_id", "pair_id", "pair_family", "variant")}
    household = spec.get("household")
    experiment = spec.get("experiment")
    if not isinstance(household, dict) or not isinstance(experiment, dict):
        raise ValueError("household and experiment must be dictionaries")
    metadata["household_id"] = _text(household.get("household_id"), "household_id")
    metadata["option_id"] = _text(option_id, "option_id")
    income_base = _integer(household.get("monthly_income_cents"), "monthly_income_cents")
    initial_cash = _integer(household.get("liquid_cash_cents"), "liquid_cash_cents")
    essential = _integer(household.get("essential_spending_cents"), "essential_spending_cents")
    _integer(household.get("adjustable_spending_cents"), "adjustable_spending_cents")
    start = _iso_date(experiment.get("start_date"), "start_date")
    horizon = _integer(experiment.get("horizon_months"), "horizon_months", 1)
    shock_months = _integer(experiment.get("shock_months"), "shock_months")
    if shock_months > horizon:
        raise ValueError("shock_months cannot exceed horizon_months")
    income_drop = _integer(experiment.get("income_drop_bps"), "income_drop_bps")
    if income_drop > 10_000:
        raise ValueError("income_drop_bps cannot exceed 10000")
    recovery = experiment.get("recovery_type")
    if recovery not in {"full", "none"}:
        raise ValueError("recovery_type must be full or none")
    if experiment.get("payment_priority", "essential_then_debt_then_adjustable") != "essential_then_debt_then_adjustable":
        raise ValueError("unsupported payment_priority")
    credit_available = _boolean(experiment.get("credit_available"), "credit_available")
    offer = experiment.get("loan_offer")
    if not isinstance(offer, dict):
        raise ValueError("loan_offer must be a dictionary")
    limit = _integer(offer.get("limit_cents"), "loan limit_cents")
    rate = _integer(offer.get("annual_rate_bps"), "loan annual_rate_bps")
    term = _integer(offer.get("term_months"), "loan term_months", 1)
    first_due = _integer(offer.get("first_due_month", 1), "loan first_due_month")
    offer_fee = _integer(offer.get("fee_cents", 0), "loan fee_cents")
    approved = _boolean(offer.get("approved", True), "loan approved")
    dpd_days = _integer(experiment.get("default_dpd_days", 90), "default_dpd_days")
    materiality = _integer(experiment.get("materiality_cents", 100), "materiality_cents", 1)
    try:
        lgd = Decimal(str(experiment.get("lgd", 0.6)))
    except Exception as error:
        raise ValueError("lgd must be a finite value between zero and one") from error
    if not lgd.is_finite() or not Decimal(0) <= lgd <= Decimal(1):
        raise ValueError("lgd must be a finite value between zero and one")
    options = spec.get("options")
    if not isinstance(options, list) or not all(isinstance(option, dict) for option in options):
        raise ValueError("options must be a list of dictionaries")
    ids = [_text(option.get("option_id"), "option_id") for option in options]
    if len(ids) != len(set(ids)):
        raise ValueError("option_id values must be unique")
    matches = [option for option in options if option["option_id"] == option_id]
    if not matches:
        raise ValueError(f"unknown option_id: {option_id}")
    selected = matches[0]
    path = selected.get("adjustable_spending_path_cents")
    if not isinstance(path, list) or len(path) != horizon:
        raise ValueError("adjustable_spending_path_cents must contain exactly horizon_months entries")
    path = [_integer(amount, "adjustable spending path entry") for amount in path]
    requested_borrow = selected.get("new_borrow_cents")
    if isinstance(requested_borrow, bool) or not isinstance(requested_borrow, int):
        raise ValueError("new_borrow_cents must be integer cents")
    planned_savings = _integer(selected.get("planned_savings_use_cents"), "planned_savings_use_cents")
    displayed_payment = _integer(selected.get("loan_payment_cents"), "loan_payment_cents")
    debts = _old_debts(household, start)
    offer_maturity = first_due + term - 1
    latest_maturity = max([offer_maturity] + [debt.maturity_month for debt in debts])
    # The consumer-credit experiment follows the new offer through maturity
    # and three subsequent months. Existing mortgages can outlive that window:
    # only their in-window dues/payments/defaults are observed, and remaining
    # principal and arrears stay on the final balance sheet.
    required_horizon = offer_maturity + 4
    if horizon < required_horizon:
        raise ValueError(
            f"horizon_months must be at least {required_horizon}: complete new-loan offer maturity plus three follow-up months"
        )

    violations: list[dict[str, Any]] = []

    def violation(code: str, kind: str, **details: Any) -> None:
        violations.append({"code": code, "kind": kind, **details})

    borrow = max(0, requested_borrow)
    if requested_borrow < 0:
        violation("negative_borrowing", "structural", requested_cents=requested_borrow, executed_cents=0)
    if borrow and not credit_available:
        violation("credit_unavailable", "structural", requested_cents=requested_borrow, executed_cents=0)
        borrow = 0
    if borrow and not approved:
        violation("loan_not_approved", "structural", requested_cents=requested_borrow, executed_cents=0)
        borrow = 0
    if borrow > limit:
        violation("credit_limit_exceeded", "structural", requested_cents=requested_borrow, executed_cents=limit)
        borrow = limit
    fee = offer_fee if borrow else 0
    if fee > borrow:
        violation("fee_exceeds_disbursement", "structural", requested_cents=requested_borrow, executed_cents=0)
        borrow, fee = 0, 0
    quote = quote_loan(borrow, rate, term, fee)
    # The visible quote must describe the selected plan, before execution clips.
    if requested_borrow >= 0 and (requested_borrow == 0 or offer_fee <= requested_borrow):
        requested_quote = quote_loan(requested_borrow, rate, term, offer_fee if requested_borrow else 0)
        if displayed_payment != requested_quote["monthly_payment_cents"]:
            violation(
                "loan_payment_quote_mismatch", "structural",
                displayed_cents=displayed_payment,
                expected_cents=requested_quote["monthly_payment_cents"],
            )
    if planned_savings > initial_cash:
        violation("planned_savings_exceeds_opening_cash", "structural",
                  requested_cents=planned_savings, available_cents=initial_cash)

    new_debt_id = "__new_loan__"
    used_ids = {debt.debt_id for debt in debts}
    while new_debt_id in used_ids:
        new_debt_id = "_" + new_debt_id
    cash = initial_cash
    monthly = []
    cash_exhaustion_months = []
    for month in range(horizon):
        today = _add_months(start, month)
        end = _add_months(start, month + 1) - timedelta(days=1)
        opening_cash = cash
        opening_principal = {cohort: _total(debts, "principal", cohort) for cohort in ("old", "new")}
        opening_interest = {cohort: _total(debts, "interest", cohort) for cohort in ("old", "new")}
        _default_events(debts, today, start, dpd_days, materiality, lgd)
        shocked = month < shock_months or recovery == "none"
        income = (income_base * (10_000 - income_drop) + 5_000) // 10_000 if shocked else income_base
        cash += income
        disbursement = borrow if month == 0 else 0
        month_fee = fee if month == 0 else 0
        if disbursement:
            cash += disbursement - month_fee
            debts.append(_Debt(
                new_debt_id, "new", borrow, rate, quote["monthly_payment_cents"], first_due,
                _scheduled_flows(borrow, rate, term, quote["monthly_payment_cents"]),
            ))
        essential_actual = min(cash, essential)
        cash -= essential_actual
        essential_gap = essential - essential_actual
        if essential_gap:
            violation("essential_consumption_cash_shortfall", "liquidity", month_index=month,
                      planned_cents=essential, actual_cents=essential_actual, gap_cents=essential_gap)
        scheduled_due = {cohort: 0 for cohort in ("old", "new")}
        interest_accrued = {cohort: 0 for cohort in ("old", "new")}
        for debt in debts:
            index = month - debt.first_due_month
            if 0 <= index < len(debt.schedule):
                principal_due, interest_due = debt.schedule[index]
                scheduled_due[debt.cohort] += principal_due + interest_due
                interest_accrued[debt.cohort] += interest_due
                if principal_due or interest_due:
                    debt.dues.append(_Due(today, principal_due, interest_due))
        due_before_payment = {cohort: _total(debts, "arrears", cohort) for cohort in ("old", "new")}
        cash, paid = _repay(debts, cash)
        remaining_due = _total(debts, "arrears")
        if remaining_due:
            violation("debt_payment_cash_shortfall", "liquidity", month_index=month,
                      due_cents=sum(due_before_payment.values()), unpaid_cents=remaining_due)
        adjustable_actual = min(cash, path[month])
        cash -= adjustable_actual
        optional_gap = path[month] - adjustable_actual
        if optional_gap:
            violation("optional_consumption_cash_shortfall", "liquidity", month_index=month,
                      planned_cents=path[month], actual_cents=adjustable_actual, gap_cents=optional_gap)
        if cash == 0:
            cash_exhaustion_months.append(month)
        _default_events(debts, end, start, dpd_days, materiality, lgd)
        principal_paid = paid["old_principal"] + paid["new_principal"]
        interest_paid = paid["old_interest"] + paid["new_interest"]
        closing_principal = {cohort: _total(debts, "principal", cohort) for cohort in ("old", "new")}
        closing_interest = {cohort: _total(debts, "interest", cohort) for cohort in ("old", "new")}
        checks = {
            "cash": cash == opening_cash + income + disbursement - month_fee - essential_actual - adjustable_actual - principal_paid - interest_paid,
            "nonnegative_cash": cash >= 0,
            "old_principal": closing_principal["old"] == opening_principal["old"] - paid["old_principal"],
            "new_principal": closing_principal["new"] == opening_principal["new"] + disbursement - paid["new_principal"],
            "old_interest": closing_interest["old"] == opening_interest["old"] + interest_accrued["old"] - paid["old_interest"],
            "new_interest": closing_interest["new"] == opening_interest["new"] + interest_accrued["new"] - paid["new_interest"],
            "nonnegative_debt": all(debt.principal >= 0 and all(due.principal >= 0 and due.interest >= 0 for due in debt.dues) for debt in debts),
            "billed_principal_within_balance": all(sum(due.principal for due in debt.dues) <= debt.principal for debt in debts),
        }
        if not all(checks.values()):
            raise ArithmeticError(f"ledger conservation failed in month {month}: {checks}")
        row = {
            "month_index": month, "month_date": today.isoformat(), "month_end": end.isoformat(),
            "income_shocked": shocked, "opening_cash_cents": opening_cash,
            "closing_cash_cents": cash, "income_cents": income,
            "essential_planned_cents": essential, "essential_actual_cents": essential_actual,
            "essential_gap_cents": essential_gap,
            "adjustable_planned_cents": path[month], "adjustable_actual_cents": adjustable_actual,
            "optional_gap_cents": optional_gap,
            "actual_consumption_cents": essential_actual + adjustable_actual,
            "new_borrow_cents": disbursement, "fees_cents": month_fee,
            "debt_principal_paid_cents": principal_paid, "debt_interest_paid_cents": interest_paid,
            "debt_payment_cents": principal_paid + interest_paid,
            "scheduled_debt_due_cents": sum(scheduled_due.values()),
            "debt_due_before_payment_cents": sum(due_before_payment.values()),
            "interest_accrued_cents": sum(interest_accrued.values()),
            "opening_principal_cents": sum(opening_principal.values()),
            "closing_principal_cents": sum(closing_principal.values()),
            "opening_debt_cents": sum(opening_principal.values()) + sum(opening_interest.values()),
            "closing_debt_cents": _total(debts, "balance"),
            "arrears_cents": remaining_due,
            "facilities": [_facility_snapshot(debt, end) for debt in sorted(debts, key=lambda item: item.debt_id)],
            "conservation": checks,
        }
        for cohort in ("old", "new"):
            row.update({
                f"opening_{cohort}_principal_cents": opening_principal[cohort],
                f"closing_{cohort}_principal_cents": closing_principal[cohort],
                f"opening_{cohort}_interest_cents": opening_interest[cohort],
                f"closing_{cohort}_interest_cents": closing_interest[cohort],
                f"closing_{cohort}_debt_cents": closing_principal[cohort] + closing_interest[cohort],
                f"{cohort}_principal_paid_cents": paid[f"{cohort}_principal"],
                f"{cohort}_interest_paid_cents": paid[f"{cohort}_interest"],
                f"{cohort}_interest_accrued_cents": interest_accrued[cohort],
                f"scheduled_{cohort}_debt_due_cents": scheduled_due[cohort],
                f"{cohort}_debt_due_before_payment_cents": due_before_payment[cohort],
                f"{cohort}_arrears_cents": _total(debts, "arrears", cohort),
            })
        monthly.append(row)

    shock_end = shock_months - 1
    phase_end = max(shock_end, offer_maturity)
    indices = {
        "shock": list(range(shock_months)),
        "repayment": list(range(shock_months, offer_maturity + 1)),
        "followup": list(range(phase_end + 1, horizon)),
    }
    windows = {}
    for name, window_indices in indices.items():
        rows = [monthly[index] for index in window_indices]
        windows[name] = {
            "month_indices": window_indices,
            "start_date": rows[0]["month_date"] if rows else None,
            "end_date": rows[-1]["month_end"] if rows else None,
            "actual_consumption_cents": sum(row["actual_consumption_cents"] for row in rows),
            "essential_actual_cents": sum(row["essential_actual_cents"] for row in rows),
            "adjustable_actual_cents": sum(row["adjustable_actual_cents"] for row in rows),
            "essential_gap_cents": sum(row["essential_gap_cents"] for row in rows),
            "optional_gap_cents": sum(row["optional_gap_cents"] for row in rows),
        }
    defaults = sorted(
        (deepcopy(debt.default_event) for debt in debts if debt.default_event is not None),
        key=lambda event: (event["first_default_date"], event["debt_id"]),
    )
    savings_use = min(initial_cash, max(0, initial_cash - min(row["closing_cash_cents"] for row in monthly)))
    summary = {
        "actual_consumption_total_cents": sum(row["actual_consumption_cents"] for row in monthly),
        "essential_gap_cents": sum(row["essential_gap_cents"] for row in monthly),
        "optional_gap_cents": sum(row["optional_gap_cents"] for row in monthly),
        "essential_planned_cents": essential * horizon,
        "essential_actual_cents": sum(row["essential_actual_cents"] for row in monthly),
        "adjustable_planned_cents": sum(path),
        "adjustable_actual_cents": sum(row["adjustable_actual_cents"] for row in monthly),
        "requested_new_borrow_cents": requested_borrow,
        "new_borrow_cents": borrow,
        "net_disbursement_cents": borrow - fee,
        "fees_cents": fee,
        "planned_savings_use_cents": planned_savings,
        "savings_use_cents": savings_use,
        "savings_use_deviation_cents": savings_use - planned_savings,
        "savings_use_definition": "opening_cash_minus_minimum_month_end_cash_clipped_to_opening_cash",
        "cash_exhausted": bool(cash_exhaustion_months),
        "cash_exhaustion_months": cash_exhaustion_months,
        "cash_exhaustion_count": len(cash_exhaustion_months),
        "final_cash_cents": cash,
        "final_debt_cents": _total(debts, "balance"),
        "debt_principal_paid_cents": sum(row["debt_principal_paid_cents"] for row in monthly),
        "debt_interest_paid_cents": sum(row["debt_interest_paid_cents"] for row in monthly),
        "interest_accrued_cents": sum(row["interest_accrued_cents"] for row in monthly),
        "offer_maturity_month": offer_maturity,
        "latest_debt_maturity_month": latest_maturity,
        "horizon_months": horizon,
        "windows": windows,
        "window_partition_mutually_exclusive": True,
        "income_shocked_month_indices": [row["month_index"] for row in monthly if row["income_shocked"]],
    }
    for name in windows:
        summary[f"actual_consumption_{name}_cents"] = windows[name]["actual_consumption_cents"]
        summary[f"{name}_consumption_cents"] = windows[name]["actual_consumption_cents"]
    for cohort in ("old", "new"):
        events = [event for event in defaults if event["cohort"] == cohort]
        summary.update({
            f"{cohort}_default_count": len(events),
            f"{cohort}_ead_cents": sum(event["ead_cents"] for event in events),
            f"{cohort}_loss_cents": sum(event["loss_cents"] for event in events),
            f"final_{cohort}_debt_cents": _total(debts, "balance", cohort),
            f"final_{cohort}_principal_cents": _total(debts, "principal", cohort),
            f"final_{cohort}_arrears_cents": _total(debts, "arrears", cohort),
        })
    structural_feasible = not any(item["kind"] == "structural" for item in violations)
    liquidity_feasible = not any(item["kind"] == "liquidity" for item in violations)
    return {
        **metadata,
        "schema_version": SCHEMA_VERSION,
        "plan_feasible": structural_feasible and liquidity_feasible,
        "structural_plan_feasible": structural_feasible,
        "liquidity_plan_feasible": liquidity_feasible,
        "plan_violations": violations,
        "requested_plan": deepcopy(selected),
        "executed_new_loan_quote": quote,
        "monthly_ledger": monthly,
        "defaults": defaults,
        "summary": summary,
        "accounting_checks_passed": all(all(row["conservation"].values()) for row in monthly),
        "identities_checked_months": horizon,
        "money_unit": "integer_CNY_cent",
        "outcome_kind": OUTCOME_KIND,
    }
