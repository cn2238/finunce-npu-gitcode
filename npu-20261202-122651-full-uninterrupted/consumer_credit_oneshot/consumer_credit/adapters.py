"""Typed one-shot choice adapters and preflight gates (standard library only).

No model is downloaded or called by importing this module.  The rule adapter is
an auditable offline comparator; it is never presented as a Laya prediction.
"""
from __future__ import annotations

import copy
import json
import math
from collections import defaultdict
from datetime import date
from typing import Any, Callable, Mapping, Sequence

SCHEMA_VERSION = "consumer_credit_oneshot_v1"
RENDERER_REFERENCE = {"max_len": 512, "head_max_len": 256, "option_max_tokens": 48}
FINANCIAL_FIELDS = (
    "monthly_income_cents", "liquid_cash_cents", "essential_spending_cents",
    "adjustable_spending_cents",
)
PRIVATE_INPUT_KEYS = {
    "scenario_id", "household_id", "pair_id", "pair_family", "variant",
    "weight", "weight_kind", "source_id", "raw_id", "source_group",
    "holdout_group", "evaluation_split", "split", "expected", "ground_truth",
    "theory_expectation", "provenance", "observed_choices",
}
SPLITS = {"train", "development", "calibration", "test", "unassigned", "synthetic_preparation"}


class ContractError(ValueError):
    """A stable, serializable validation error that never supplies a fallback."""

    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code = code
        self.details = details

    def as_dict(self) -> dict:
        return {"code": self.code, "message": str(self), **self.details}


def strict_json_loads(text: str) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError("Non-finite JSON number: " + value)

    def unique_object(pairs: list[tuple]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON object key: " + key)
            result[key] = value
        return result

    result = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)
    def check_finite(value: Any) -> None:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Non-finite JSON number from numeric overflow")
        if isinstance(value, dict):
            for child in value.values():
                check_finite(child)
        elif isinstance(value, list):
            for child in value:
                check_finite(child)
    check_finite(result)
    return result


def _integer(value: Any, field: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError("exact_integer_required", "Exact integer financial inputs are required; brackets and unknowns need an explicit overlay.", field=field)


def _finite_number(value: Any, field: str, minimum: float = 0, maximum: float | None = None, strict_minimum: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError("finite_number_required", "A finite numeric value is required.", field=field)
    if value < minimum or (strict_minimum and value == minimum) or (maximum is not None and value > maximum):
        raise ContractError("numeric_value_out_of_range", "The numeric value is outside its documented range.", field=field)


def _text(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError("nonempty_string_required", "A nonempty string is required.", field=field)


def validate_household(household: dict) -> None:
    if not isinstance(household, dict):
        raise ContractError("invalid_household", "Household input must be an object.")
    _text(household.get("household_id"), "household_id")
    for field in FINANCIAL_FIELDS:
        _integer(household.get(field), field)
    _finite_number(household.get("weight"), "weight", strict_minimum=True)
    _text(household.get("weight_kind"), "weight_kind")
    if not isinstance(household.get("provenance"), dict) or not household["provenance"]:
        raise ContractError("missing_financial_provenance", "Financial provenance must identify assigned and source-derived inputs.")
    debts = household.get("existing_debts")
    if not isinstance(debts, list):
        raise ContractError("invalid_existing_debts", "existing_debts must be an explicit list; absence is not zero debt.")
    seen = set()
    for debt in debts:
        if not isinstance(debt, dict):
            raise ContractError("invalid_debt", "Each existing debt must be a contract object.")
        _text(debt.get("debt_id"), "debt_id")
        if debt["debt_id"] in seen:
            raise ContractError("duplicate_debt_id", "Existing debt IDs must be unique.", debt_id=debt["debt_id"])
        seen.add(debt["debt_id"])
        for field in ("principal_cents", "annual_rate_bps", "monthly_payment_cents"):
            _integer(debt.get(field), "existing_debts." + field)
        _integer(debt.get("term_months"), "existing_debts.term_months", 1)
        _integer(debt.get("first_due_month", 0), "existing_debts.first_due_month")
    split = household.get("evaluation_split", "synthetic_preparation" if household["provenance"].get("record_type") == "synthetic_test" else "unassigned")
    if split not in SPLITS:
        raise ContractError("unknown_evaluation_split", "Use an explicit train/development/calibration/test split or an unassigned preparation split.")
    if "holdout_group" in household:
        _text(household["holdout_group"], "holdout_group")


def private_group(household: Mapping) -> str:
    """Source category and demographic group are not respondent holdout IDs."""
    return str(household.get("holdout_group", household["household_id"]))


def evaluation_split(household: Mapping) -> str:
    if "evaluation_split" in household:
        return str(household["evaluation_split"])
    return "synthetic_preparation" if household.get("provenance", {}).get("record_type") == "synthetic_test" else "unassigned"


def validate_group_splits(households: Sequence[dict]) -> list[dict]:
    """Report every contaminated group; derived personas must share one split."""
    splits: dict[str, set] = defaultdict(set)
    ids: dict[str, list] = defaultdict(list)
    for household in households:
        group = private_group(household)
        splits[group].add(evaluation_split(household))
        ids[group].append(household["household_id"])
    return [
        {"code": "holdout_group_crosses_splits", "message": "A respondent/persona derivation group occurs in multiple splits.",
         "holdout_group": group, "splits": sorted(split_names), "household_ids": ids[group]}
        for group, split_names in sorted(splits.items()) if len(split_names) > 1
    ]


def _private_keys(value: Any, path: str = "") -> list[str]:
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = path + "." + str(key) if path else str(key)
            if str(key).lower() in PRIVATE_INPUT_KEYS:
                found.append(child_path)
            found.extend(_private_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_private_keys(child, f"{path}[{index}]"))
    return found


def validate_scenario(scenario: dict) -> None:
    if not isinstance(scenario, dict) or scenario.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("unsupported_schema", "Expected " + SCHEMA_VERSION + ".")
    for field in ("scenario_id", "pair_id", "pair_family"):
        _text(scenario.get(field), field)
    if scenario.get("variant") not in {"baseline", "intervention"}:
        raise ContractError("unknown_variant", "Pair variants must be baseline and intervention.")
    validate_household(scenario.get("household"))
    experiment = scenario.get("experiment")
    if not isinstance(experiment, dict):
        raise ContractError("missing_experiment", "Experiment assumptions must be explicit.")
    try:
        date.fromisoformat(experiment.get("start_date", ""))
    except (TypeError, ValueError) as exc:
        raise ContractError("invalid_start_date", "The experiment start date must be an ISO calendar date.") from exc
    _integer(experiment.get("horizon_months"), "horizon_months", 1)
    _integer(experiment.get("shock_months"), "shock_months")
    if experiment["shock_months"] > experiment["horizon_months"]:
        raise ContractError("shock_exceeds_horizon", "Shock duration exceeds the execution horizon.")
    _integer(experiment.get("income_drop_bps"), "income_drop_bps")
    if experiment["income_drop_bps"] > 10000:
        raise ContractError("income_drop_out_of_range", "Income drop is bounded by 10000 basis points.")
    if experiment.get("recovery_type") not in {"full", "none"}:
        raise ContractError("unknown_recovery_type", "Recovery must be full or none.")
    if not isinstance(experiment.get("credit_available"), bool):
        raise ContractError("missing_credit_availability", "Credit availability must be an explicit boolean.")
    for field in ("default_dpd_days", "materiality_cents"):
        _integer(experiment.get(field), field, 1)
    _finite_number(experiment.get("lgd"), "lgd", maximum=1)
    if experiment.get("payment_priority") != "essential_then_debt_then_adjustable":
        raise ContractError("unsupported_payment_priority", "Use the documented essential/debt/adjustable payment order.")
    offer = experiment.get("loan_offer")
    if not isinstance(offer, dict):
        raise ContractError("missing_loan_offer", "Even no-credit controls need the common notional contract for window alignment.")
    for field in ("limit_cents", "annual_rate_bps", "first_due_month", "fee_cents"):
        _integer(offer.get(field), "loan_offer." + field)
    _integer(offer.get("term_months"), "loan_offer.term_months", 1)
    if not isinstance(offer.get("approved"), bool):
        raise ContractError("missing_approval_assumption", "Loan approval must be explicit.")
    last_due = offer["first_due_month"] + offer["term_months"] - 1
    if experiment["horizon_months"] < last_due + 4:
        raise ContractError("insufficient_default_followup", "The horizon must cover three monthly observations after the new consumer loan's last due date.")
    options = scenario.get("options")
    if not isinstance(options, list) or not options:
        raise ContractError("missing_options", "A nonempty finite option set is required.")
    option_ids = []
    for option in options:
        if not isinstance(option, dict):
            raise ContractError("invalid_option", "Each option must be an object.")
        _text(option.get("option_id"), "option_id")
        option_ids.append(option["option_id"])
        for field in ("new_borrow_cents", "planned_savings_use_cents", "loan_payment_cents"):
            _integer(option.get(field), "options." + field)
        path = option.get("adjustable_spending_path_cents")
        if not isinstance(path, list) or len(path) != experiment["horizon_months"]:
            raise ContractError("invalid_spending_path", "The fixed adjustable-spending path must have one exact value per horizon month.")
        for value in path:
            _integer(value, "adjustable_spending_path_cents")
    if len(set(option_ids)) != len(option_ids):
        raise ContractError("duplicate_option_id", "Option IDs must be unique.")
    request = scenario.get("model_input")
    if not isinstance(request, dict) or set(request) != {"state", "questions"}:
        raise ContractError("invalid_model_input", "The decision request contains exactly state and questions.")
    if not isinstance(request["state"], dict):
        raise ContractError("invalid_state", "state must be an object.")
    questions = request["questions"]
    if not isinstance(questions, dict) or set(questions) != {"action"}:
        raise ContractError("invalid_questions", "Exactly one typed action question is required.")
    action = questions["action"]
    if not isinstance(action, dict) or action.get("type") != "choice":
        raise ContractError("invalid_question_type", "action must use the native choice type.")
    criteria = action.get("criteria")
    if not isinstance(criteria, dict) or set(criteria) != set(option_ids):
        raise ContractError("criteria_option_mismatch", "Criteria must contain the exact feasible option IDs.")
    _text(action.get("instructions"), "action.instructions")
    for key, visible_text in criteria.items():
        _text(visible_text, "criteria." + key)
    leaks = _private_keys(request)
    if leaks:
        raise ContractError("private_metadata_in_model_input", "Private IDs, source groups, weights and targets must stay outside the decision request.", fields=leaks)
    # Make JSON compatibility an explicit preflight condition rather than silently
    # converting interval objects, decimals or non-finite values into numbers.
    try:
        json.dumps(request, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractError("non_json_model_input", "The request must be finite strict JSON.") from exc


def parse_prediction(payload: Any, allowed_option_ids: Sequence[str]) -> dict:
    """Parse canonical action or native ``answers.action.choice`` without guessing.

    An optional JSONL envelope has ``prediction`` containing one of these objects.
    Numeric class indices, free prose, multiple actions and unsupported IDs are
    rejected.  Probabilities, when present, must cover every presented option.
    """
    if isinstance(payload, str):
        try:
            payload = strict_json_loads(payload)
        except (ValueError, TypeError) as exc:
            raise ContractError("invalid_prediction_json", "Prediction is not a strict JSON object.") from exc
    if not isinstance(payload, dict):
        raise ContractError("invalid_prediction_shape", "Prediction must be a typed choice object.")
    if "prediction" in payload:
        payload = payload["prediction"]
        if not isinstance(payload, dict):
            raise ContractError("invalid_prediction_shape", "The prediction envelope must contain an object.")
    if "answers" in payload and "action" in payload:
        raise ContractError("ambiguous_prediction", "Use either native answers or canonical action, not both.")
    if "answers" in payload:
        answers = payload["answers"]
        if not isinstance(answers, dict) or set(answers) != {"action"}:
            raise ContractError("multiple_or_missing_actions", "Native answers must contain exactly action.")
        action = answers["action"]
        response_format = "native_laya_answers"
    else:
        action = payload.get("action")
        response_format = "canonical_action"
    if not isinstance(action, dict) or ("type" in action and action["type"] != "choice"):
        raise ContractError("invalid_prediction_shape", "action must be a choice object with a string choice.")
    choice = action.get("choice")
    if not isinstance(choice, str) or choice not in allowed_option_ids:
        raise ContractError("invalid_option_id", "The chosen ID is absent from the presented option set.", allowed_option_ids=list(allowed_option_ids))
    normalized = {"type": "choice", "choice": choice, "response_format": response_format}
    if "probabilities" in action:
        probabilities = action["probabilities"]
        if not isinstance(probabilities, dict) or set(probabilities) != set(allowed_option_ids):
            raise ContractError("probability_option_mismatch", "Probabilities must cover exactly the presented option IDs.")
        for value in probabilities.values():
            _finite_number(value, "probabilities", maximum=1)
        if not math.isclose(sum(probabilities.values()), 1.0, rel_tol=0, abs_tol=1e-6):
            raise ContractError("probabilities_not_normalized", "Choice probabilities must sum to one within 1e-6.")
        normalized["probabilities"] = {key: probabilities[key] for key in allowed_option_ids}
    return normalized


def validate_persona_for_real_model(scenario: dict) -> None:
    """A formal persona-conditioned choice cannot silently receive budget only."""
    persona = scenario["model_input"]["state"].get("household_persona")
    if not isinstance(persona, dict):
        raise ContractError("missing_public_persona", "Real model runs require the public persona text or whitelisted descriptive profile in state.household_persona.")
    text = persona.get("text")
    public_profile = persona.get("public_profile")
    has_text = isinstance(text, str) and bool(text.strip())
    if isinstance(text, dict):
        has_text = any(isinstance(value, str) and value.strip() for value in text.values())
    has_profile = isinstance(public_profile, dict) and bool(public_profile)
    if persona.get("status") == "pending_persona_delivery" or not (has_text or has_profile):
        raise ContractError("missing_public_persona", "A pending persona must be delivered before real persona-conditioned predictions; rule/stub preparation can still run.")


def baseline_metadata(seed: int = 20261012, persona_revision: str = "synthetic_households_v1") -> dict:
    return {
        "model_kind": "offline_rule_baseline", "checkpoint": "no_model_checkpoint_used",
        "model_revision": "liquidity_priority_rule_v1", "tokenizer_revision": "not_used_by_rule_baseline",
        "native_laya_interface": "Laya choice state/questions",
        "inference_config": {"rule": "known_cashflow_projection_then_consumption_then_lower_debt", "renderer_reference_only": copy.deepcopy(RENDERER_REFERENCE)},
        "option_order_policy": "preserve_prepared_order", "seed": seed,
        "persona_revision": persona_revision, "pending_real_model_validation": True,
        "formal_population_ready": False,
    }


def validate_model_metadata(metadata: dict, external: bool = False) -> None:
    if not isinstance(metadata, dict):
        raise ContractError("missing_model_metadata", "Run metadata must be an object.")
    for field in ("model_kind", "checkpoint", "model_revision", "tokenizer_revision", "option_order_policy", "persona_revision"):
        _text(metadata.get(field), field)
    if external and metadata["model_kind"] not in {"external_model_prediction", "explicit_stub", "offline_rule_baseline"}:
        raise ContractError("unknown_prediction_kind", "External replay must declare external_model_prediction, explicit_stub or offline_rule_baseline.")
    if external and metadata["model_kind"] == "external_model_prediction":
        for field in ("checkpoint", "model_revision", "tokenizer_revision", "persona_revision"):
            if metadata[field].lower().startswith(("pending", "unknown", "set_before", "replace_")):
                raise ContractError("unresolved_model_metadata", "A real prediction run needs frozen checkpoint, tokenizer and persona revisions.", field=field)
    _integer(metadata.get("seed"), "seed")
    if not isinstance(metadata.get("inference_config"), dict):
        raise ContractError("missing_inference_config", "Record the actual inference/renderer configuration, including precision and truncation decisions.")
    def secret_keys(value: Any) -> list[str]:
        names = []
        if isinstance(value, dict):
            for key, child in value.items():
                if str(key).lower() in {"api_key", "access_token", "authorization", "password", "secret"}:
                    names.append(str(key))
                names.extend(secret_keys(child))
        elif isinstance(value, list):
            for child in value:
                names.extend(secret_keys(child))
        return names
    if secret_keys(metadata):
        raise ContractError("credentials_not_metadata", "Credentials must never be placed in experiment metadata.")
    try:
        json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractError("invalid_model_metadata", "Metadata must be finite strict JSON.") from exc


class RuleBaselineAdapter:
    """One fixed, disclosed heuristic; no downstream ledger outcomes are queried.

    Project each offered plan using known shock income and scheduled payments.
    Minimize the largest cumulative funding deficit; then prefer greater planned
    shock consumption, less new principal and the presented order.  The projection
    omits interest/principal allocation and arrears ageing; the engine computes
    these after the single choice, without changing the plan.
    """

    def predict(self, scenario: dict) -> dict:
        household, experiment = scenario["household"], scenario["experiment"]
        offer = experiment["loan_offer"]
        by_id = {option["option_id"]: option for option in scenario["options"]}
        order = list(scenario["model_input"]["questions"]["action"]["criteria"])
        scores = []
        for index, option_id in enumerate(order):
            option = by_id[option_id]
            borrow = option["new_borrow_cents"]
            structurally_allowed = not borrow or (experiment["credit_available"] and offer["approved"] and borrow <= offer["limit_cents"] and borrow >= offer["fee_cents"])
            if not structurally_allowed:
                continue
            cash = household["liquid_cash_cents"] + borrow - (offer["fee_cents"] if borrow else 0)
            minimum_cash = cash
            for month, adjustable in enumerate(option["adjustable_spending_path_cents"]):
                shocked = month < experiment["shock_months"] or experiment["recovery_type"] == "none"
                income = household["monthly_income_cents"]
                if shocked:
                    income = (income * (10000 - experiment["income_drop_bps"]) + 5000) // 10000
                old_due = sum(debt["monthly_payment_cents"] for debt in household["existing_debts"] if debt.get("first_due_month", 0) <= month < debt.get("first_due_month", 0) + debt["term_months"])
                new_due = option["loan_payment_cents"] if borrow and offer["first_due_month"] <= month < offer["first_due_month"] + offer["term_months"] else 0
                cash += income - household["essential_spending_cents"] - adjustable - old_due - new_due
                minimum_cash = min(minimum_cash, cash)
            deficit = max(0, -minimum_cash)
            shock_consumption = sum(option["adjustable_spending_path_cents"][:experiment["shock_months"]])
            scores.append(((deficit, -shock_consumption, borrow, index), option_id))
        if not scores:
            raise ContractError("no_rule_feasible_option", "No structurally permitted option is available to the rule baseline.")
        score, choice = min(scores)
        return {"answers": {"action": {"choice": choice}}, "prediction_kind": "offline_rule_baseline",
                "rule": "liquidity_priority_rule_v1", "projection_funding_deficit_cents": score[0]}


class PythonCallableAdapter:
    """Plug in a local ``predict(state, questions)`` callable, without IDs/targets."""

    def __init__(self, predict: Callable[[dict, dict], dict]):
        if not callable(predict):
            raise TypeError("predict must be callable")
        self.predict_callable = predict

    def predict(self, scenario: dict) -> dict:
        request = copy.deepcopy(scenario["model_input"])
        return self.predict_callable(request["state"], request["questions"])
