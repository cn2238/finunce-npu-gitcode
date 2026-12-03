#!/usr/bin/env python3
"""Create a compact, reproducible summary from an Ascend L1 profile."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def number(value: object) -> float:
    text = str(value).strip().strip('"').replace("\t", "")
    return float(text) if text else 0.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def top_group(rows: list[dict[str, str]], key: str, duration_key: str, limit: int = 20) -> list[dict[str, object]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row.get(key, "")].append(number(row.get(duration_key, 0)))
    result = []
    for name, values in grouped.items():
        result.append({
            "name": name,
            "count": len(values),
            "total_us": round(sum(values), 3),
            "mean_us": round(statistics.mean(values), 3),
            "min_us": round(min(values), 3),
            "max_us": round(max(values), 3),
        })
    return sorted(result, key=lambda item: (-float(item["total_us"]), str(item["name"])))[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile_output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.profile_output.resolve()

    kernel_rows = read_csv(root / "kernel_details.csv")
    task_rows = read_csv(root / "task_time.csv")
    api_rows = read_csv(root / "api_statistic.csv")
    op_rows = read_csv(root / "op_statistic.csv")
    step_rows = read_csv(root / "step_trace_time.csv")

    # Keep representative metadata for each kernel name while aggregating all rows.
    kernel_meta: dict[str, dict[str, object]] = {}
    for row in kernel_rows:
        name = row.get("Name", "")
        kernel_meta.setdefault(name, {
            "type": row.get("Type", ""),
            "accelerator_core": row.get("Accelerator Core", ""),
        })
    kernels = top_group(kernel_rows, "Name", "Duration(us)")
    for item in kernels:
        item.update(kernel_meta.get(str(item["name"]), {}))

    task_groups: dict[str, list[float]] = defaultdict(list)
    for row in task_rows:
        task_groups[row.get("kernel_type", "")].append(number(row.get("task_time(us)", 0)))
    task_summary = [
        {"kernel_type": name, "count": len(values), "total_us": round(sum(values), 3),
         "mean_us": round(statistics.mean(values), 3)}
        for name, values in task_groups.items()
    ]
    task_summary.sort(key=lambda item: (-float(item["total_us"]), str(item["kernel_type"])))

    api_summary = []
    for row in api_rows:
        api_summary.append({
            "name": row.get("API Name", ""),
            "count": int(float(row.get("Count", 0) or 0)),
            "total_us": number(row.get("Time(us)", 0)),
            "avg_us": number(row.get("Avg(us)", 0)),
        })
    api_summary.sort(key=lambda item: (-float(item["total_us"]), str(item["name"])))

    op_summary = []
    for row in op_rows:
        op_summary.append({
            "name": row.get("OP Type", ""),
            "core_type": row.get("Core Type", ""),
            "count": int(float(row.get("Count", 0) or 0)),
            "total_us": number(row.get("Total Time(us)", 0)),
            "avg_us": number(row.get("Avg Time(us)", 0)),
            "ratio_pct": number(row.get("Ratio(%)", 0)),
        })
    op_summary.sort(key=lambda item: (-float(item["total_us"]), str(item["name"])))

    steps = []
    for row in step_rows:
        steps.append({
            "device_id": row.get("Device_id", ""),
            "step": row.get("Step", ""),
            "computing_us": number(row.get("Computing", 0)),
            "communication_not_overlapped_us": number(row.get("Communication(Not Overlapped)", 0)),
            "overlapped_us": number(row.get("Overlapped", 0)),
            "communication_us": number(row.get("Communication", 0)),
            "free_us": number(row.get("Free", 0)),
            "stage_us": number(row.get("Stage", 0)),
            "bubble_us": number(row.get("Bubble", 0)),
            "preparing_us": number(row.get("Preparing", 0)),
        })

    trace_summary: dict[str, object] = {}
    trace_path = root / "trace_view.json"
    if trace_path.exists():
        events = json.loads(trace_path.read_text(encoding="utf-8"))
        by_category: dict[str, list[float]] = defaultdict(list)
        by_name: dict[str, list[float]] = defaultdict(list)
        for event in events:
            category = str(event.get("cat", "<none>"))
            duration = number(event.get("dur", 0))
            by_category[category].append(duration)
            by_name[str(event.get("name", "<unnamed>"))].append(duration)
        trace_summary = {
            "event_count": len(events),
            "category_summary": [
                {"category": name, "count": len(values), "total_us": round(sum(values), 3),
                 "mean_us": round(statistics.mean(values), 3)}
                for name, values in sorted(by_category.items(), key=lambda pair: -sum(pair[1]))
            ],
            "top_event_names": [
                {"name": name, "count": len(values), "total_us": round(sum(values), 3),
                 "mean_us": round(statistics.mean(values), 3)}
                for name, values in sorted(by_name.items(), key=lambda pair: -sum(pair[1]))[:30]
            ],
        }

    payload = {
        "profile_output": str(root),
        "files": {name: (root / name).exists() for name in [
            "api_statistic.csv", "op_statistic.csv", "operator_details.csv",
            "kernel_details.csv", "task_time.csv", "step_trace_time.csv",
            "trace_view.json", "analysis.db",
        ]},
        "kernel_rows": len(kernel_rows),
        "top_kernels": kernels,
        "task_type_summary": task_summary,
        "api_rows": len(api_rows),
        "total_api_calls": sum(int(float(row.get("Count", 0) or 0)) for row in api_rows),
        "top_apis": api_summary[:20],
        "op_rows": len(op_rows),
        "top_operators": op_summary[:20],
        "steps": steps,
        "trace": trace_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
