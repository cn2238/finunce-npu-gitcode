"""Read the delivered coded persona bank and select whole rows without replacement.

This is a data adapter, not an inference runner. PyArrow and NumPy are optional
dependencies needed only for the delivered Parquet format. The bank's description
script is retained as a data resource, but this module does not execute it.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import zipfile

from .financial_overlay import assign_household, load_policy
from .population import FLOW_CUTS


def decode_row(coded: dict, codebooks: dict) -> dict:
    """Decode known schema columns; source row numbers are backend metadata."""
    result = {}
    for name, labels in codebooks.items():
        value = coded.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < len(labels):
            raise ValueError(f"Invalid code in {name}: {value!r}")
        result[name] = "unknown" if labels[value] == "not_applicable" else labels[value]
    return result


def iter_decoded_personas(parquet_path: str | Path, manifest: dict, batch_size: int = 4096,
                          start_row: int = 0):
    """Stream complete records, retaining the original one-based bank row number."""
    import pyarrow.parquet as pq

    codebooks = manifest["codebooks"]
    parquet = pq.ParquetFile(parquet_path)
    columns = list(codebooks)
    if "source_row_number" in parquet.schema_arrow.names:
        columns.append("source_row_number")
    if not 0 <= start_row <= parquet.metadata.num_rows:
        raise ValueError("start_row must be a valid zero-based input position")
    offset, first_group = 0, 0
    while first_group < parquet.num_row_groups:
        count = parquet.metadata.row_group(first_group).num_rows
        if offset + count > start_row:
            break
        offset += count
        first_group += 1
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns,
                                     row_groups=range(first_group, parquet.num_row_groups)):
        skip = min(batch.num_rows, max(0, start_row - offset))
        offset += skip
        if skip == batch.num_rows:
            continue
        batch = batch.slice(skip)
        for coded in batch.to_pylist():
            offset += 1
            yield int(coded.get("source_row_number", offset)), decode_row(coded, codebooks)


def iter_assigned_households(parquet_path: str | Path, manifest: dict, renderer,
                             policy: dict | None = None, batch_size: int = 4096,
                             start_row: int = 0):
    """Keep the existing financial environment and supplied persona renderer."""
    policy = policy or load_policy()
    for source_row_number, row in iter_decoded_personas(parquet_path, manifest, batch_size, start_row):
        row["persona_text"] = renderer(row)
        household = assign_household(row, source_row_number, policy)
        household["provenance"].update({
            "persona_bank": 'delivered_private_synthetic_bank_10m',
            "source_row_number": source_row_number,
            "persona_observation_status": "synthesized_from_survey_distributions_not_original_household_observations",
        })
        yield household


def prepare_bank(source_zip: str | Path, output: str | Path, target_rows: int = 2_000_000,
                 seed: int = 20261013) -> dict:
    """Select an equal-inclusion random panel and profile source and selected rows.

    The seed is an ordinary sampling setting. No content fingerprints are used.
    All financial brackets and associations are retained, including deficit rows.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    source_zip, output = Path(source_zip), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = ("unique_10m.parquet", "manifest.json", "describe_personas.py", "gb6565_2015_titles.csv")
    with zipfile.ZipFile(source_zip) as archive:
        for name in names:
            destination = output / name
            with archive.open("persona_10m/" + name) as source, destination.open("wb") as handle:
                while block := source.read(1024 * 1024):
                    handle.write(block)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    codebooks = manifest["codebooks"]
    names = list(codebooks)
    parquet = pq.ParquetFile(output / "unique_10m.parquet")
    total_rows = parquet.metadata.num_rows
    if not 1 <= target_rows <= total_rows:
        raise ValueError("target_rows must be positive and no larger than the delivered bank")
    if set(parquet.schema_arrow.names) != set(names):
        raise ValueError("Parquet columns and delivered codebooks disagree")
    chosen = np.sort(np.random.default_rng(seed).choice(total_rows, target_rows, replace=False))
    if len(chosen) > 1 and not bool(np.all(chosen[1:] > chosen[:-1])):
        raise ValueError("Repeated selected source row number")
    np.save(output / "selected_row_indices.npy", chosen + 1)
    raw_counts = {name: np.zeros(len(labels), dtype=np.int64) for name, labels in codebooks.items()}
    selected_counts = {name: np.zeros(len(labels), dtype=np.int64) for name, labels in codebooks.items()}
    issues, selected_issues = Counter(), Counter()
    counts_joint = np.zeros((len(codebooks["income.household_income_bracket"]),
                             len(codebooks["extended.financial_asset_bracket"]),
                             len(codebooks["extended.debt_amount_bracket"])), dtype=np.int64)
    selected_joint = np.zeros_like(counts_joint)
    offset, selected_total = 0, 0
    selected_path = output / "selected_2m.parquet"

    def indicator(values, name, label):
        return values[name] == codebooks[name].index(label)

    def check_issues(values):
        none_amount = indicator(values, "extended.debt_amount_bracket", "none")
        none_type = indicator(values, "extended.debt_type", "none")
        graduate = indicator(values, "decision_maker.education", "graduate")
        upper = np.array([float("inf") if label == "unknown" or FLOW_CUTS["consumption.total"][int(label[1:])] is None
                          else FLOW_CUTS["consumption.total"][int(label[1:])] for label in codebooks["consumption.total"]])
        component_lower = np.zeros(len(values["consumption.total"]))
        for suffix in ("food", "clothing", "housing", "transport_comm", "education", "health", "other"):
            name = "consumption." + suffix
            lower = np.array([0 if label == "unknown" else FLOW_CUTS[name][int(label[1:]) - 1] for label in codebooks[name]])
            component_lower += lower[values[name]]
        return {
            "age65plus_but_no_elder": indicator(values, "decision_maker.age_group", "65_plus") & indicator(values, "household.has_elder_65plus", "no"),
            "single_adult_with_child": indicator(values, "household.household_size", "1") & indicator(values, "household.has_child_under_18", "yes"),
            "zero_debt_amount_with_positive_type": none_amount & ~none_type & ~indicator(values, "extended.debt_type", "unknown"),
            "zero_debt_type_with_positive_amount": none_type & ~none_amount & ~indicator(values, "extended.debt_amount_bracket", "unknown"),
            "graduate_farming_or_retirement": graduate & (indicator(values, "decision_maker.employment_status", "farming") | indicator(values, "decision_maker.employment_status", "retired")),
            "component_lower_bounds_exceed_total_upper": component_lower >= upper[values["consumption.total"]],
        }

    schema = parquet.schema_arrow.append(pa.field("source_row_number", pa.int64()))
    with pq.ParquetWriter(selected_path, schema, compression="zstd") as writer:
        for batch in parquet.iter_batches(batch_size=100_000, columns=names):
            values = {name: batch.column(i).to_numpy(zero_copy_only=False) for i, name in enumerate(names)}
            count = batch.num_rows
            left = int(np.searchsorted(chosen, offset))
            right = int(np.searchsorted(chosen, offset + count))
            local = chosen[left:right] - offset
            for name, labels in codebooks.items():
                column = values[name]
                if batch.column(names.index(name)).null_count or int(column.min()) < 0 or int(column.max()) >= len(labels):
                    raise ValueError(f"Missing or out-of-range codes in {name}, rows after {offset}")
                raw_counts[name] += np.bincount(column, minlength=len(labels))
                selected_counts[name] += np.bincount(column[local], minlength=len(labels))
            income = values["income.household_income_bracket"]
            assets = values["extended.financial_asset_bracket"]
            debt = values["extended.debt_amount_bracket"]
            np.add.at(counts_joint, (income, assets, debt), 1)
            np.add.at(selected_joint, (income[local], assets[local], debt[local]), 1)
            for name, mask in check_issues(values).items():
                issues[name] += int(mask.sum())
                selected_issues[name] += int(mask[local].sum())
            if len(local):
                selected = pa.Table.from_batches([batch.take(pa.array(local))])
                selected = selected.append_column("source_row_number", pa.array(chosen[left:right] + 1, type=pa.int64()))
                writer.write_table(selected)
            offset += count
            selected_total += len(local)
    if offset != total_rows or selected_total != target_rows:
        raise ValueError("Source or selected row counts changed during conversion")

    def distributions(counts, denominator):
        return {name: [{"category": label, "rows": int(n), "share": int(n) / denominator}
                       for label, n in zip(codebooks[name], numbers)] for name, numbers in counts.items()}

    def joint_rows(counts, denominator):
        fields = ("income.household_income_bracket", "extended.financial_asset_bracket", "extended.debt_amount_bracket")
        return [{"category": "|".join(codebooks[f][i] for f, i in zip(fields, pos)),
                 "rows": int(counts[tuple(pos)]), "share": int(counts[tuple(pos)]) / denominator}
                for pos in np.argwhere(counts > 0)]

    summary = {
        "persona_bank_revision": 'delivered_persona_10m_privates_20261013',
        "source_rows": total_rows, "source_row_groups": parquet.num_row_groups,
        "selected_rows": selected_total, "schema_columns": names,
        "selection": {"method": "simple_random_without_replacement", "seed": seed,
                      "inclusion_probability": target_rows / total_rows,
                      "ordering": "original_bank_order", "weight_kind": "equal_weight_for_selected_panel",
                      "duplicate_selected_source_row_numbers": 0},
        "logical_credit_access_decisions": selected_total * 2,
        "source_manifest_population_rows": manifest.get("population_rows"),
        "source_facts": manifest.get("facts"),
        "source_selection": "Delivered reader says first 10M distinct records in shard order with known financial assets, debt amount/type, investment and trust; this is a selected synthetic bank.",
        "interpretation": "Survey-supported synthetic persona bank; this is not 2M directly observed survey households or a calibrated national population panel.",
        "consistency_issue_counts_source": dict(issues),
        "consistency_issue_counts_selected": dict(selected_issues),
        "issue_handling": "Flags retained for reporting; no financial brackets changed and no records silently dropped.",
        "distributions_source": distributions(raw_counts, total_rows),
        "distributions_selected": distributions(selected_counts, target_rows),
        "joint_income_assets_debt_source": joint_rows(counts_joint, total_rows),
        "joint_income_assets_debt_selected": joint_rows(selected_joint, target_rows),
        "max_absolute_marginal_share_difference": max(abs(int(a) / total_rows - int(b) / target_rows)
                                                     for name in names for a, b in zip(raw_counts[name], selected_counts[name])),
    }
    (output / "population_preparation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("source_rows", "selected_rows", "logical_credit_access_decisions", "consistency_issue_counts_source", "consistency_issue_counts_selected", "max_absolute_marginal_share_difference")}, ensure_ascii=False))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-rows", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=20261013)
    args = parser.parse_args(argv)
    prepare_bank(args.source_zip, args.output, args.target_rows, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
