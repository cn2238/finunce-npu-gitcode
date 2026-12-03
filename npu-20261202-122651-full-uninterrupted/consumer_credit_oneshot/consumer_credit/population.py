"""Profile and calibrate household records without resampling attributes apart."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random

MISSING = {'', 'unknown', 'na', 'n/a', 'null', 'none_missing'}
PROFILE_FIELDS = (
    'household.urban_rural', 'household.region', 'household.household_size',
    'household.has_child_under_18', 'household.has_elder_65plus',
    'decision_maker.age_group', 'decision_maker.gender', 'decision_maker.employment_status',
    'income.household_income_bracket', 'consumption.total',
    'extended.financial_asset_bracket', 'extended.debt_amount_bracket',
    'joint.income_asset_debt',
)
FLOW_CUTS = {
    'income.household_income_bracket': [0, 20000, 50000, 100000, 200000, None],
    'income.personal_income_bracket': [0, 20000, 50000, 100000, 200000, None],
    'consumption.total': [0, 20000, 50000, 100000, 200000, None],
    'consumption.food': [0, 6000, 15000, 30000, 60000, None],
    'consumption.clothing': [0, 1000, 3000, 8000, 20000, None],
    'consumption.housing': [0, 2000, 6000, 15000, 40000, None],
    'consumption.transport_comm': [0, 2000, 6000, 15000, 40000, None],
    'consumption.education': [0, 1000, 5000, 15000, 40000, None],
    'consumption.health': [0, 1000, 3000, 10000, 30000, None],
    'consumption.other': [0, 2000, 6000, 15000, 40000, None],
    'extended.financial_asset_bracket': [0, 10000, 50000, 200000, 500000, None],
}
DEBT_CUTS = [0, 10000, 20000, 50000, 100000, 200000, 300000, 500000, 1000000, 2000000, 5000000, None]

def bracket_interval(field: str, value: str) -> dict | None:
    """Return the actual field-specific interval; never invent an exact amount."""
    value = str(value).strip()
    if value.lower() in MISSING:
        return None
    if value == 'negative':
        return {'lower': None, 'upper': 0, 'lower_closed': False, 'upper_closed': False, 'kind': 'negative_observed'}
    if field == 'extended.debt_amount_bracket':
        if value == 'none':
            return {'lower': 0, 'upper': 0, 'lower_closed': True, 'upper_closed': True, 'kind': 'observed_zero'}
        if value.startswith('d') and value[1:].isdigit() and 1 <= int(value[1:]) <= 11:
            i = int(value[1:]) - 1
            return {'lower': DEBT_CUTS[i], 'upper': DEBT_CUTS[i + 1], 'lower_closed': False, 'upper_closed': True, 'kind': 'stock_bracket'}
        raise ValueError(f'Unknown debt bracket: {value}')
    if field not in FLOW_CUTS or value not in {'b1', 'b2', 'b3', 'b4', 'b5'}:
        raise ValueError(f'Unknown field/bracket: {field}/{value}')
    i = int(value[1:]) - 1
    cuts = FLOW_CUTS[field]
    return {'lower': cuts[i], 'upper': cuts[i + 1], 'lower_closed': True, 'upper_closed': False,
            'kind': 'stock_bracket' if field.startswith('extended.') else 'annual_flow_bracket'}

def load_persona_rows(path: str | Path) -> list[dict]:
    with Path(path).open('r', encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for index, row in enumerate(rows, 1):
        local_id = (row.get('_household_key') or row.get('household_id')
                    or row.get('persona_id') or row.get('agent_id'))
        source_id = row.get('provenance.source_id', '')
        has_source_id = source_id is not None and str(source_id).strip().lower() not in MISSING
        group = row.get('_source_group') or row.get('source_group')
        if not group:
            group = (row.get('provenance.source_dataset', 'unknown') + '|' + source_id
                     if has_source_id else local_id or f'persona-{index}')
        row['_household_key'] = local_id or (
            group + '|' + row.get('provenance.source_wave', 'unknown') if has_source_id else f'persona-{index}')
        row['_source_group'] = group
        row['joint.income_asset_debt'] = '|'.join(row.get(k, 'unknown') for k in (
            'income.household_income_bracket', 'extended.financial_asset_bracket', 'extended.debt_amount_bracket'))
    return rows

def valid_source_weights(rows: list[dict]) -> list[float]:
    weights = []
    for index, row in enumerate(rows):
        try:
            weight = float(row['provenance.weight'])
        except (KeyError, ValueError, TypeError):
            raise ValueError(f'Row {index} has no usable source weight; an explicit prototype equal-weight policy is required') from None
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f'Row {index} source weight must be positive and finite')
        weights.append(weight)
    return weights

def kish_ess(weights: list[float]) -> float:
    total = sum(weights)
    return total * total / sum(w * w for w in weights) if total else 0.0

def distributions(rows: list[dict], weights: list[float], fields=PROFILE_FIELDS) -> dict:
    if len(rows) != len(weights):
        raise ValueError('Row and weight counts differ')
    total = sum(weights)
    result = {}
    for field in fields:
        counts, weighted = Counter(), defaultdict(float)
        for row, weight in zip(rows, weights):
            category = row.get(field, 'unknown')
            counts[category] += 1
            weighted[category] += weight
        result[field] = [{'category': cat, 'rows': counts[cat], 'unweighted_share': counts[cat] / len(rows),
                          'weighted_share': weighted[cat] / total} for cat in sorted(counts)]
    return result

def profile_personas(path: str | Path) -> dict:
    rows = load_persona_rows(path)
    if not rows:
        raise ValueError('Persona file contains no rows')
    columns = [k for k in rows[0] if not k.startswith('_') and k != 'joint.income_asset_debt']
    try:
        weights = valid_source_weights(rows)
        weight_status = 'source_weights_with_unknown_sample_inclusion_probabilities'
    except ValueError:
        weights = [1.0] * len(rows)
        weight_status = 'equal_weights_for_descriptive_prototype_only'
    issues, issue_examples = Counter(), defaultdict(list)
    expected_extra = sorted(set(columns) - {
        'provenance.source_dataset', 'provenance.source_wave', 'provenance.source_id',
        'provenance.survey_unit', 'provenance.reference_year', 'provenance.weight', 'provenance.record_type',
        'household.household_size', 'household.urban_rural', 'household.region', 'household.has_child_under_18',
        'household.has_elder_65plus', 'household.housing_tenure', 'decision_maker.age_group',
        'decision_maker.education', 'decision_maker.employment_status', 'decision_maker.gender',
        'decision_maker.marital_status', 'decision_maker.occupation', 'income.household_income_bracket',
        'income.main_income_source', 'income.personal_income_bracket', 'consumption.total',
        'consumption.food', 'consumption.clothing', 'consumption.housing', 'consumption.transport_comm',
        'consumption.education', 'consumption.health', 'consumption.other', 'extended.financial_asset_bracket',
        'extended.debt_type', 'extended.debt_amount_bracket', 'extended.risk_preference',
        'extended.financial_literacy', 'extended.income_expenditure_status', 'extended.investment_activity',
        'extended.general_trust', 'extended.insurance_coverage'})
    for row in rows:
        found = []
        if row.get('decision_maker.age_group') == '65_plus' and row.get('household.has_elder_65plus') == 'no':
            found.append('age65plus_but_no_elder')
        if row.get('extended.debt_amount_bracket') == 'none' and row.get('extended.debt_type') not in {'none', 'unknown', ''}:
            found.append('zero_debt_amount_with_positive_debt_type')
        if row.get('extended.debt_type') == 'none' and row.get('extended.debt_amount_bracket', '').startswith('d'):
            found.append('zero_debt_type_with_positive_debt_amount')
        try:
            total = bracket_interval('consumption.total', row.get('consumption.total', 'unknown'))
            parts = [bracket_interval('consumption.' + k, row.get('consumption.' + k, 'unknown'))
                     for k in ('food', 'clothing', 'housing', 'transport_comm', 'education', 'health', 'other')]
            known = [p for p in parts if p is not None and p['lower'] is not None]
            if total and total['upper'] is not None and known and sum(p['lower'] for p in known) >= total['upper']:
                found.append('component_lower_bounds_exceed_total_upper_bound')
        except ValueError:
            found.append('invalid_monetary_bracket')
        for issue in found:
            issues[issue] += 1
            if len(issue_examples[issue]) < 10:
                issue_examples[issue].append(row['_household_key'])
    missing = {k: sum(str(row.get(k, '')).strip().lower() in MISSING for row in rows) for k in columns}
    keys = Counter(row['_household_key'] for row in rows)
    return {
        'rows': len(rows), 'columns': len(columns), 'column_names': columns,
        'source_dataset_counts': dict(Counter(r.get('provenance.source_dataset', 'unknown') for r in rows)),
        'source_wave_counts': dict(Counter(r.get('provenance.source_wave', 'unknown') for r in rows)),
        'duplicate_source_record_rows': sum(n - 1 for n in keys.values()),
        'missing_counts': missing, 'additional_columns_vs_39_field_schema': expected_extra,
        'weight_status': weight_status, 'weight_sum': sum(weights), 'weight_min': min(weights),
        'weight_max': max(weights), 'kish_effective_sample_size': kish_ess(weights),
        'distributions': distributions(rows, weights), 'consistency_issue_counts': dict(issues),
        'consistency_issue_examples': dict(issue_examples),
        'lineage_status': 'user_confirmed_private_fields_synthesized_households; per_field_donor_receipts_pending',
        'financial_execution_ready': False,
        'financial_input_requirements': ['exact_or_explicit_scenario_monthly_income', 'liquid_cash_separate_from_financial_assets',
                                         'essential_and_adjustable_consumption', 'observed_or_explicitly_assigned_existing_debt_contracts'],
        'representativeness': 'sample_profile_only; no_national_household_calibration_claim',
    }

def rake_weights(rows: list[dict], targets: dict, base_weights: list[float] | None = None,
                 max_iterations: int = 200, tolerance: float = 1e-8,
                 max_weight_ratio: float = 20.0) -> dict:
    """Rake entire records. Positive targets without sample support are errors."""
    if not rows or not targets:
        raise ValueError('Rows and target distributions are required')
    base = list(base_weights if base_weights is not None else valid_source_weights(rows))
    if len(base) != len(rows) or any(not math.isfinite(w) or w <= 0 for w in base):
        raise ValueError('Base weights must match rows and be positive finite values')
    baseline_total = sum(base)
    normalized_base = [w / baseline_total for w in base]
    weights = list(normalized_base)
    for field, mapping in targets.items():
        if any(not math.isfinite(float(v)) or v < 0 for v in mapping.values()) or abs(sum(mapping.values()) - 1) > 1e-8:
            raise ValueError(f'{field}: target shares must be finite nonnegative fractions summing to one')
        observed = {row.get(field, 'unknown') for row in rows}
        if observed - set(mapping):
            raise ValueError(f'{field}: targets omit observed categories including unknown: {sorted(observed - set(mapping))}')
        unsupported = [cat for cat, share in mapping.items() if share > 0 and cat not in observed]
        if unsupported:
            raise ValueError(f'{field}: positive targets have no sample support: {unsupported}')
    max_error = math.inf
    for iteration in range(1, max_iterations + 1):
        for field, target in targets.items():
            observed_weights = defaultdict(float)
            for row, weight in zip(rows, weights):
                observed_weights[row.get(field, 'unknown')] += weight
            for index, row in enumerate(rows):
                category = row.get(field, 'unknown')
                target_value, current = target[category], observed_weights[category]
                if target_value > 0 and current == 0:
                    raise ValueError(f'{field}: incompatible target intersections left a structural zero')
                weights[index] *= target_value / current if current else 0
            total = sum(weights)
            if total <= 0:
                raise ValueError('Targets removed all sample mass')
            weights = [w / total for w in weights]
        errors = []
        for field, target in targets.items():
            actual = defaultdict(float)
            for row, weight in zip(rows, weights):
                actual[row.get(field, 'unknown')] += weight
            errors.extend(abs(actual[cat] - share) for cat, share in target.items())
        max_error = max(errors)
        if max_error <= tolerance:
            break
    ratios = [w / b for w, b in zip(weights, normalized_base)]
    return {'weights': weights, 'iterations': iteration, 'converged': max_error <= tolerance,
            'max_share_error': max_error, 'kish_effective_sample_size': kish_ess(weights),
            'max_weight_ratio': max(ratios), 'weight_ratio_gate_passed': max(ratios) <= max_weight_ratio,
            'joint_record_preservation': True, 'attribute_generation': False}

def systematic_multiplicities(weights: list[float], population_size: int, seed: int = 20261012) -> list[int]:
    """Compressed systematic resampling in O(records), including billion-size N."""
    if not isinstance(population_size, int) or isinstance(population_size, bool) or population_size < 1:
        raise ValueError('Population size must be a positive integer')
    if not weights or any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError('Sampling weights must be finite nonnegative with positive mass')
    total, cumulative, previous = sum(weights), 0.0, 0
    offset = random.Random(seed).random()
    multiplicities = []
    for index, weight in enumerate(weights):
        cumulative += weight / total
        upto = population_size if index == len(weights) - 1 else min(population_size, max(previous, math.ceil(population_size * cumulative - offset)))
        multiplicities.append(upto - previous)
        previous = upto
    return multiplicities

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['profile', 'calibrate'])
    parser.add_argument('--persona-csv', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--targets')
    parser.add_argument('--population-size', type=int, default=1000)
    args = parser.parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = profile_personas(args.persona_csv)
    (output / 'persona_profile.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.command == 'calibrate':
        if not args.targets:
            parser.error('calibrate requires --targets with declared population and source')
        config = json.loads(Path(args.targets).read_text(encoding='utf-8'))
        if not config.get('target_population') or not config.get('target_source') or not config.get('purpose'):
            raise ValueError('Targets require target_population, target_source, and purpose')
        rows = load_persona_rows(args.persona_csv)
        result = rake_weights(rows, config['targets'])
        result['target_definition'] = config
        if not result['converged'] or not result['weight_ratio_gate_passed']:
            result['population_ready'] = False
        else:
            result['population_ready'] = config['purpose'] == 'formal_population_calibration' and config.get('sample_inclusion_probability_verified') is True
        counts = systematic_multiplicities(result['weights'], args.population_size)
        result['compressed_records'] = [{'household_key': row['_household_key'], 'source_group': row['_source_group'],
                                         'weight': w, 'multiplicity': n} for row, w, n in zip(rows, result.pop('weights'), counts)]
        result['requested_multiplicity_total'] = args.population_size
        result['materialized_households'] = 0
        result['unique_source_records'] = len(rows)
        (output / 'population_configuration.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'rows': report['rows'], 'kish_ess': report['kish_effective_sample_size'], 'financial_execution_ready': False,
                      'output': str(output.resolve())}, ensure_ascii=False))

if __name__ == '__main__':
    main()
