#!/usr/bin/env python3
"""Reproducible CPU/NPU benchmark for the native SHARP-421M SFT checkpoint."""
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
from contextlib import nullcontext
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
PROJECT = Path(__file__).resolve().parents[3]
REQUEST = PACKAGE / "example_request.json"
sys.path.insert(0, str(PROJECT / "src" / "laya"))


def sync(device: str) -> None:
    if device.startswith("npu"):
        import torch
        torch.npu.synchronize()


def npu_mem(index: int = 0):
    import torch
    free, total = torch.npu.mem_get_info(index)
    return {"free_mib": free / 2**20, "total_mib": total / 2**20,
            "used_mib": (total - free) / 2**20}


def smi() -> dict:
    try:
        p = subprocess.run(["npu-smi", "info"], text=True, capture_output=True,
                           timeout=15, check=False)
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"returncode": -1, "error": repr(exc)}


def process_snapshot() -> str:
    try:
        return subprocess.run(["ps", "-eo", "user,pid,etime,%cpu,%mem,cmd"],
                              text=True, capture_output=True, check=False).stdout
    except Exception as exc:
        return repr(exc)


def disk_snapshot(path: Path) -> dict:
    usage = shutil.disk_usage(path)
    return {"path": str(path), "total_bytes": usage.total, "used_bytes": usage.used,
            "free_bytes": usage.free}


class NpuMonitor:
    def __init__(self, index: int, interval: float = 1.0):
        self.index = index
        self.interval = interval
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            row = {"time": time.time(), "smi": smi()}
            try:
                row["runtime_mem"] = npu_mem(self.index)
            except Exception as exc:
                row["runtime_mem_error"] = repr(exc)
            self.samples.append(row)
            self.stop.wait(self.interval)

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=20)


class StageRecorder:
    """Measure preprocessing, pure forward and postprocessing on one Agent.

    Preprocessing is the interval from request entry until the first _forward call,
    therefore it includes tokenization and collate. _forward is surrounded by NPU
    synchronization and postprocessing is _decode_answers plus response assembly.
    """
    def __init__(self, agent, device: str):
        self.agent = agent
        self.device = device
        self._orig_forward = agent._forward
        self._orig_decode = agent._decode_answers
        self.pending = None
        self.preprocess = 0.0
        self.forward = 0.0
        self.postprocess = 0.0
        self.forward_calls = 0

        def wrapped_forward(batch):
            now = time.perf_counter()
            if self.pending is not None:
                self.preprocess += (now - self.pending) * 1000.0
                self.pending = None
            sync(self.device)
            start = time.perf_counter()
            out = self._orig_forward(batch)
            sync(self.device)
            self.forward += (time.perf_counter() - start) * 1000.0
            self.forward_calls += 1
            return out

        def wrapped_decode(*args, **kwargs):
            start = time.perf_counter()
            out = self._orig_decode(*args, **kwargs)
            self.postprocess += (time.perf_counter() - start) * 1000.0
            return out

        agent._forward = wrapped_forward
        agent._decode_answers = wrapped_decode

    def start(self):
        self.pending = time.perf_counter()

    def finish(self):
        if self.pending is not None:
            self.preprocess += (time.perf_counter() - self.pending) * 1000.0
            self.pending = None

    def reset(self):
        self.pending = None
        self.preprocess = self.forward = self.postprocess = 0.0
        self.forward_calls = 0


def percentile(values, q):
    vals = sorted(values)
    if not vals:
        return float("nan")
    rank = (len(vals) - 1) * q
    lo = int(math.floor(rank)); hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (rank - lo)


def finite_output(out: dict) -> bool:
    try:
        for answer in out.get("answers", {}).values():
            for key in ("probabilities", "confidence", "answer_confidence"):
                value = answer.get(key)
                if isinstance(value, dict):
                    if any(not math.isfinite(float(x)) for x in value.values()): return False
                elif value is not None and not math.isfinite(float(value)):
                    return False
            act = answer.get("action", {}).get("act_probability")
            if act is not None and not math.isfinite(float(act)): return False
        return True
    except Exception:
        return False


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def autocast_context(device: str, precision: str):
    import torch
    if precision == "bf16":
        return torch.autocast(device_type="cpu" if device == "cpu" else "npu",
                              dtype=torch.bfloat16)
    return nullcontext()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--npu-index", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--progress", type=Path)
    args = ap.parse_args()
    os.environ.setdefault("USE_TF", "0"); os.environ.setdefault("USE_TORCH", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
        if not torch.npu.is_available(): raise RuntimeError("torch.npu unavailable")
        torch.npu.set_device(args.device.split(",")[0])
    torch.set_num_threads(args.cpu_threads)
    try: torch.set_num_interop_threads(args.cpu_threads)
    except RuntimeError: pass
    torch.backends.mha.set_fastpath_enabled(False)
    request = json.loads(REQUEST.read_text(encoding="utf-8"))
    result = {
        "model": "ya9919/sharp-421m-sft-200k",
        "model_revision": "e911ddb292bf94fedfddf24af40a1f8192b714c2",
        "model_path": str(PACKAGE), "request_path": str(REQUEST),
        "device_requested": args.device, "precision": args.precision.upper(),
        "mode": "Eager", "compile": False, "fast": False,
        "mha_fastpath_enabled": torch.backends.mha.get_fastpath_enabled(),
        "cpu_threads": torch.get_num_threads(), "warmup_count": args.warmup,
        "repeats_requested": args.repeats, "formal": [], "warmup": [],
        "errors": [], "start_time": time.time(),
        "resource_start": {"smi": smi() if args.device.startswith("npu") else None,
                           "processes": process_snapshot(),
                           "disk": disk_snapshot(PROJECT)},
    }
    from laya.agent import Agent
    load_start = time.perf_counter()
    agent = Agent(str(PACKAGE), device=args.device, compile=False, fast=False)
    sync(args.device)
    result["model_loading_time_ms"] = (time.perf_counter() - load_start) * 1000.0
    result["device_resolved"] = str(agent.device)
    result["parameter_devices"] = sorted({str(p.device) for p in agent.model.parameters()})
    result["parameter_dtype"] = str(next(agent.model.parameters()).dtype)
    result["agent_dtype"] = str(agent.dtype)
    result["request_sha256"] = hashlib.sha256(REQUEST.read_bytes()).hexdigest()
    monitor = NpuMonitor(args.npu_index) if args.device.startswith("npu") else None
    recorder = StageRecorder(agent, args.device)

    def call():
        sync(args.device)
        recorder.reset(); recorder.start()
        start = time.perf_counter()
        try:
            with torch.no_grad(), autocast_context(args.device, args.precision):
                out = agent.predict(request["state"], request["questions"])
            sync(args.device)
            recorder.finish()
            e2e = (time.perf_counter() - start) * 1000.0
            return {"ok": True, "e2e_ms": e2e, "preprocess_ms": recorder.preprocess,
                    "forward_ms": recorder.forward, "postprocess_ms": recorder.postprocess,
                    "unattributed_ms": e2e - recorder.preprocess - recorder.forward - recorder.postprocess,
                    "forward_calls": recorder.forward_calls, "finite": finite_output(out),
                    "output": out, "output_sha256": hashlib.sha256(canonical(out).encode()).hexdigest()}
        except Exception as exc:
            recorder.finish()
            return {"ok": False, "error": repr(exc), "preprocess_ms": recorder.preprocess,
                    "forward_ms": recorder.forward, "postprocess_ms": recorder.postprocess}

    for i in range(args.warmup):
        row = call(); result["warmup"].append(row)
        if not row["ok"]: result["errors"].append({"phase": "warmup", "index": i, **row})
    if monitor: monitor.start()
    for i in range(args.repeats):
        row = call(); result["formal"].append(row)
        if not row["ok"]: result["errors"].append({"phase": "formal", "index": i, **row})
        if args.progress:
            args.progress.parent.mkdir(parents=True, exist_ok=True)
            args.progress.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        if not row["ok"]: break
    if monitor: monitor.finish()
    good = [x for x in result["formal"] if x.get("ok")]
    result["formal_completed"] = len(good)
    for field in ["e2e_ms", "preprocess_ms", "forward_ms", "postprocess_ms", "unattributed_ms"]:
        vals = [float(x[field]) for x in good]
        result[field + "_stats"] = {"mean": statistics.mean(vals) if vals else None,
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0 if vals else None,
            "p50": percentile(vals, .5) if vals else None,
            "p95": percentile(vals, .95) if vals else None,
            "min": min(vals) if vals else None, "max": max(vals) if vals else None}
    e2e = [x["e2e_ms"] for x in good]; fw = [x["forward_ms"] for x in good]
    result["throughput_requests_per_s"] = (1000.0 * len(good) / sum(e2e)) if e2e else None
    result["forward_throughput_requests_per_s"] = (1000.0 * len(good) / sum(fw)) if fw else None
    result["outputs_finite"] = all(x.get("finite", False) for x in good)
    result["outputs_identical"] = len({x.get("output_sha256") for x in good}) <= 1
    result["choice_sequence"] = [x.get("output", {}).get("answers", {}).get("decision01", {}).get("choice") for x in good]
    result["resource_end"] = {"smi": smi() if args.device.startswith("npu") else None,
                               "runtime_mem": npu_mem(args.npu_index) if args.device.startswith("npu") else None,
                               "processes": process_snapshot(), "disk": disk_snapshot(PROJECT)}
    result["npu_monitor"] = monitor.samples if monitor else []
    result["end_time"] = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"device": result.get("device_resolved"), "formal_completed": len(good),
                      "load_ms": result.get("model_loading_time_ms"),
                      "e2e_mean_ms": result["e2e_ms_stats"]["mean"],
                      "forward_mean_ms": result["forward_ms_stats"]["mean"],
                      "throughput": result["throughput_requests_per_s"],
                      "finite": result["outputs_finite"], "identical": result["outputs_identical"]},
                     ensure_ascii=False))
    if len(good) != args.repeats or result["errors"] or not result["outputs_finite"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
