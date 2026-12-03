#!/usr/bin/env python3
"""Independent L1 torch_npu profile for one warmed SHARP-421M-3rounds-MLX request."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parents[1]
CHECKPOINT = HERE.parent / "converted_checkpoint"
PROJECT_ROOT = HERE.parents[3]
REQUEST_PATH = MODEL_ROOT / "example_request.json"
sys.path.insert(0, str(PROJECT_ROOT / "src" / "laya"))


def smi() -> dict:
    try:
        p = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10, check=False)
        return {"returncode": p.returncode, "raw": p.stdout + p.stderr}
    except Exception as exc:
        return {"returncode": -1, "raw": repr(exc)}


def disk(path: Path) -> dict:
    u = shutil.disk_usage(path)
    return {"path": str(path), "free_gib": u.free / 2**30, "used_bytes": u.used,
            "free_bytes": u.free, "total_bytes": u.total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    os.environ["USE_TF"] = "0"
    os.environ["USE_TORCH"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["LAYA_CPU_AMP"] = ""
    import torch
    import torch_npu  # noqa: F401
    from laya.agent import Agent

    torch.set_num_threads(4)
    torch.npu.set_device("npu:0")
    torch.backends.mha.set_fastpath_enabled(False)
    request = json.loads(REQUEST_PATH.read_text(encoding="utf-8"))
    before = {"smi": smi(), "disk": disk(out)}

    load_start = time.perf_counter()
    agent = Agent(str(CHECKPOINT), device="npu:0", fast=False, compile=False)
    torch.npu.synchronize()
    load_ms = (time.perf_counter() - load_start) * 1000.0
    amp = torch.autocast(device_type="npu", dtype=torch.bfloat16)
    warmup_ms = []
    for _ in range(args.warmup):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), amp:
            result = agent.predict(request["state"], request["questions"])
        torch.npu.synchronize()
        warmup_ms.append((time.perf_counter() - t0) * 1000.0)

    profile_dir = out / "l1_profile"
    if profile_dir.exists():
        # Keep old profiles out of the new sample; this only touches our own output directory.
        shutil.rmtree(profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
    )
    prof = torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        experimental_config=exp_cfg,
        with_stack=False,
        record_shapes=True,
        profile_memory=False,
    )
    profile_start = time.perf_counter()
    prof.start()
    torch.npu.synchronize()
    prof_t0 = time.perf_counter()
    with torch.no_grad(), amp:
        prof_result = agent.predict(request["state"], request["questions"])
    torch.npu.synchronize()
    prof_latency_ms = (time.perf_counter() - prof_t0) * 1000.0
    prof.step()
    prof.stop()
    profile_wall_ms = (time.perf_counter() - profile_start) * 1000.0
    after = {"smi": smi(), "disk": disk(out)}

    payload = {
        "model": "SHARP-421M-3rounds-MLX",
        "checkpoint_path": str(CHECKPOINT),
        "request_path": str(REQUEST_PATH),
        "device": "npu:0",
        "precision": "BF16 autocast with FP32 runtime parameters from FP16 MLX source",
        "mode": "Eager",
        "fast": False,
        "compile": False,
        "mha_fastpath_enabled": torch.backends.mha.get_fastpath_enabled(),
        "profiler_level": "L1",
        "profile_dir": str(profile_dir),
        "warmup_count": args.warmup,
        "model_loading_time_ms": load_ms,
        "warmup_latency_ms": warmup_ms,
        "profiled_request_latency_ms": prof_latency_ms,
        "profile_wall_time_ms": profile_wall_ms,
        "parameter_devices": sorted({str(p.device) for p in agent.model.parameters()}),
        "parameter_dtype": str(next(agent.model.parameters()).dtype),
        "output": prof_result,
        "finite_output": all(
            isinstance(x, (int, float)) and (not isinstance(x, float) or __import__("math").isfinite(x))
            for x in [prof_result["answers"]["decision01"]["answer_confidence"]]
        ),
        "resource_snapshots": {"before": before, "after": after},
    }
    (out / "profile_metadata.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
