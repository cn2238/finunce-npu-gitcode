#!/usr/bin/env python3
"""CPU/NPU benchmark for the converted SHARP-421M-3rounds-MLX checkpoint.

The benchmark intentionally uses the existing Laya Agent and private phase
boundaries that make up predict_batch: preprocessing/tokenization and collation,
the synchronized device forward, and postprocessing including D2H/decode.
Benchmark and profiler runs are separate processes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parents[1]
CHECKPOINT = HERE.parent / "converted_checkpoint"
PROJECT_ROOT = HERE.parents[3]
REQUEST_PATH = MODEL_ROOT / "example_request.json"
sys.path.insert(0, str(PROJECT_ROOT / "src" / "laya"))


def sync(device: str) -> None:
    if device.startswith("npu"):
        import torch
        torch.npu.synchronize()


def smi_raw() -> tuple[int, str]:
    try:
        p = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10, check=False)
        return p.returncode, p.stdout + p.stderr
    except Exception as exc:
        return -1, repr(exc)


def smi_target_row(raw: str, index: int = 0) -> str | None:
    pattern = re.compile(r"^\|\s*%d\s+Ascend910\b.*$" % index)
    return next((line.strip() for line in raw.splitlines() if pattern.match(line)), None)


def runtime_mem(index: int = 0) -> dict[str, float]:
    import torch
    free, total = torch.npu.mem_get_info(index)
    return {"free_mib": free / 2**20, "total_mib": total / 2**20,
            "used_mib": (total - free) / 2**20}


class NpuMonitor:
    def __init__(self, index: int = 0, interval: float = 1.0):
        self.index = index
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="sharp421m-3rounds-mlx-npu-monitor", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        while not self.stop.is_set():
            rc, raw = smi_raw()
            row: dict[str, Any] = {"time": time.time(), "returncode": rc,
                                   "target_row": smi_target_row(raw, self.index)}
            try:
                row["runtime_mem"] = runtime_mem(self.index)
            except Exception as exc:
                row["runtime_mem_error"] = repr(exc)
            self.samples.append(row)
            self.stop.wait(self.interval)

    def finish(self) -> None:
        self.stop.set()
        self.thread.join(timeout=12)


def disk_snapshot(path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    return {"path": str(path), "total_bytes": usage.total, "used_bytes": usage.used,
            "free_bytes": usage.free, "free_gib": usage.free / 2**30}


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    return True


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def metrics(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(values),
        "std_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def phase_request(agent, state: Any, questions: dict[str, Any], device: str, precision: str) -> tuple[dict[str, Any], dict[str, float], dict[str, bool]]:
    """Run one semantically equivalent predict_batch request with phase timing."""
    import torch
    from laya.common import collate_items

    e2e_start = time.perf_counter()
    sync(device)

    pre_start = time.perf_counter()
    ids = list(questions.keys())
    for qid in ids:
        agent._check_question(qid, questions[qid])
    internal = {qid: agent._to_internal(questions[qid]) for qid in ids}
    items = agent._encode_state(state, ids, internal)
    batch = collate_items([items], agent.tok.pad_token_id)
    pre_ms = (time.perf_counter() - pre_start) * 1000.0

    sync(device)
    forward_start = time.perf_counter()
    amp = torch.autocast(device_type="cpu" if device == "cpu" else "npu", dtype=torch.bfloat16) if precision == "bf16" else torch.autocast(device_type="cpu", enabled=False)
    with torch.no_grad(), amp:
        logits, act = agent._infer(batch)
    sync(device)
    forward_ms = (time.perf_counter() - forward_start) * 1000.0

    post_start = time.perf_counter()
    logits_np = logits.float().cpu().numpy()
    act_np = torch.softmax(act.float(), -1).cpu().numpy()
    # The device-to-host copies above are blocking in this path; keep an
    # explicit synchronization before closing the full E2E timing boundary.
    sync(device)
    answers = agent._decode_answers(logits_np, act_np, items, ids, internal, 0)
    att = batch["attention_mask"]
    stats = [item["state_stats"] for item in items]
    usage = {
        "input_tokens": int(att.sum()),
        "output_tokens": 0,
        "state_tokens": stats[0]["state_tokens"],
        "state_tokens_dropped": max(s["state_tokens_dropped"] for s in stats),
        "truncated": any(s["truncated"] for s in stats),
        "truncated_questions": [qid for qid, s in zip(ids, stats) if s["truncated"]],
    }
    result = {"model": "laya-rl-agent", "answers": answers, "usage": usage}
    post_ms = (time.perf_counter() - post_start) * 1000.0
    e2e_ms = (time.perf_counter() - e2e_start) * 1000.0
    phases = {"preprocess_ms": pre_ms, "forward_ms": forward_ms,
              "postprocess_ms": post_ms, "e2e_ms": e2e_ms}
    checks = {
        "result_finite": finite(result),
        "logits_finite": bool(torch.isfinite(logits).all().item()),
        "act_finite": bool(torch.isfinite(act).all().item()),
    }
    return result, phases, checks


def run(args: argparse.Namespace) -> None:
    os.environ["USE_TF"] = "0"
    os.environ["USE_TORCH"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["LAYA_CPU_AMP"] = ""

    import torch
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
        if not torch.npu.is_available():
            raise RuntimeError("torch.npu is unavailable")
        torch.npu.set_device(args.device)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.mha.set_fastpath_enabled(False)
    request = json.loads(REQUEST_PATH.read_text(encoding="utf-8"))

    disk_before = disk_snapshot(HERE)
    smi_before = None
    mem_before = None
    if args.device.startswith("npu"):
        rc, raw = smi_raw()
        smi_before = {"returncode": rc, "target_row": smi_target_row(raw), "raw": raw}
        mem_before = runtime_mem()

    load_start = time.perf_counter()
    from laya.agent import Agent
    agent = Agent(str(CHECKPOINT), device=args.device, fast=False, compile=False)
    sync(args.device)
    load_ms = (time.perf_counter() - load_start) * 1000.0
    expected_type = torch.device(args.device).type
    if agent.device.type != expected_type:
        raise RuntimeError(f"requested {args.device}, resolved {agent.device}")
    parameter_devices = sorted({str(p.device) for p in agent.model.parameters()})
    parameter_dtype = str(next(agent.model.parameters()).dtype)
    if parameter_dtype != "torch.float32":
        raise RuntimeError(f"expected FP32 runtime parameters, got {parameter_dtype}")

    # Warmup is deliberately excluded from all formal statistics.
    warmup_rows = []
    for _ in range(args.warmup):
        result, phases, checks = phase_request(agent, request["state"], request["questions"], args.device, args.precision)
        warmup_rows.append({"phases": phases, "checks": checks, "output": result})

    monitor = NpuMonitor() if args.device.startswith("npu") else None
    if monitor:
        monitor.start()
    formal_rows = []
    try:
        for _ in range(args.repeats):
            result, phases, checks = phase_request(agent, request["state"], request["questions"], args.device, args.precision)
            formal_rows.append({"phases": phases, "checks": checks, "output": result})
    finally:
        if monitor:
            monitor.finish()

    smi_after = None
    mem_after = None
    if args.device.startswith("npu"):
        sync(args.device)
        rc, raw = smi_raw()
        smi_after = {"returncode": rc, "target_row": smi_target_row(raw), "raw": raw}
        mem_after = runtime_mem()

    disk_after = disk_snapshot(HERE)
    phase_values = {name: [row["phases"][name] for row in formal_rows]
                    for name in ("preprocess_ms", "forward_ms", "postprocess_ms", "e2e_ms")}
    output_strings = [canonical(row["output"]) for row in formal_rows]
    first_output = formal_rows[0]["output"]
    checks = {
        "all_result_finite": all(row["checks"]["result_finite"] for row in formal_rows),
        "all_logits_finite": all(row["checks"]["logits_finite"] for row in formal_rows),
        "all_act_finite": all(row["checks"]["act_finite"] for row in formal_rows),
        "outputs_identical": len(set(output_strings)) == 1,
    }
    result = {
        "model": "SHARP-421M-3rounds-MLX",
        "source_model_path": str(MODEL_ROOT),
        "checkpoint_path": str(CHECKPOINT),
        "request_path": str(REQUEST_PATH),
        "device_requested": args.device,
        "device_resolved": str(agent.device),
        "precision": "BF16 autocast with FP32 runtime parameters from FP16 MLX source" if args.precision == "bf16" else "FP32 runtime compute from FP16 MLX source",
        "mode": "Eager",
        "fast": False,
        "compile": False,
        "mha_fastpath_enabled": torch.backends.mha.get_fastpath_enabled(),
        "cpu_threads": torch.get_num_threads(),
        "warmup_count": args.warmup,
        "formal_repeats": args.repeats,
        "model_loading_time_ms": load_ms,
        "warmup_phase_samples": warmup_rows,
        "phase_metrics": {name: metrics(values) for name, values in phase_values.items()},
        "formal_phase_samples": formal_rows,
        "correctness": checks,
        "output_sha256": hashlib.sha256(output_strings[0].encode()).hexdigest(),
        "output": first_output,
        "parameter_devices": parameter_devices,
        "parameter_dtype": parameter_dtype,
        "disk_before": disk_before,
        "disk_after": disk_after,
    }
    if args.device.startswith("npu"):
        result.update({"npu_index": 0, "npu_smi_before": smi_before, "npu_smi_after": smi_after,
                       "npu_runtime_mem_before": mem_before, "npu_runtime_mem_after": mem_after,
                       "npu_monitor_samples": monitor.samples if monitor else []})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"device": args.device, "model_loading_time_ms": load_ms,
                      "phase_metrics": result["phase_metrics"], "correctness": checks}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cpu", "npu:0"), required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--output", type=Path, required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
