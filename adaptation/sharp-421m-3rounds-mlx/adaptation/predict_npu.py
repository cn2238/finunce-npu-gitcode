#!/usr/bin/env python3
"""Single-request CPU/NPU correctness validation for the converted MLX checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(__file__).resolve().parent / "converted_checkpoint"
sys.path.insert(0, str(ROOT / "src" / "laya"))


def sync(device: str) -> None:
    if device.startswith("npu"):
        torch.npu.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cpu", "npu:0"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--request", type=Path, default=MODEL_ROOT / "example_request.json")
    args = ap.parse_args()

    device = args.device
    if device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(device)
    torch.backends.mha.set_fastpath_enabled(False)
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_TORCH", "1")

    from laya.agent import Agent

    request = json.loads(args.request.read_text(encoding="utf-8"))
    load_start = time.perf_counter()
    agent = Agent(str(CHECKPOINT), device=device, fast=False, compile=False)
    sync(device)
    load_ms = (time.perf_counter() - load_start) * 1000.0

    sync(device)
    infer_start = time.perf_counter()
    amp = torch.autocast(device_type="cpu" if device == "cpu" else "npu", dtype=torch.bfloat16)
    with torch.no_grad(), amp:
        result = agent.predict(request["state"], request["questions"])
    sync(device)
    infer_ms = (time.perf_counter() - infer_start) * 1000.0

    payload = {
        "model": "sharp-421m-3rounds-mlx",
        "precision": "BF16 autocast",
        "source_checkpoint": str(MODEL_ROOT / "model.safetensors"),
        "converted_checkpoint": str(CHECKPOINT / "model.safetensors"),
        "device_requested": device,
        "device_resolved": str(agent.device),
        "parameter_devices": sorted({str(p.device) for p in agent.model.parameters()}),
        "parameter_dtype": str(next(agent.model.parameters()).dtype),
        "fast_path": False,
        "compile": False,
        "transformer_mha_fastpath": False,
        "model_loading_time_ms": load_ms,
        "single_inference_time_ms": infer_ms,
        "output": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
