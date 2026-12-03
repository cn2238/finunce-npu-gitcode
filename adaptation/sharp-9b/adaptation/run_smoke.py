#!/usr/bin/env python3
"""Functional smoke entry for the SHARP-9B LoRA package."""
import argparse, json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
BASE = PKG / "qwen3.5-9b"
REQ = PKG / "example_request.json"
sys.path.insert(0, str(PKG / "vendor")); sys.path.insert(0, str(HERE))
from qwen_decision import DecisionPredictor


def sync(spec: str):
    if not spec.startswith("npu"):
        return
    import torch
    for value in [x.strip() for x in spec.split(",") if x.strip()]:
        try:
            torch.npu.synchronize(torch.device(value))
        except TypeError:
            torch.npu.set_device(value); torch.npu.synchronize()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    import torch
    torch.set_num_threads(4); torch.set_num_interop_threads(4)
    if a.device.startswith("npu"):
        import torch_npu
        torch.npu.set_device(a.device.split(",")[0])
    torch.backends.mha.set_fastpath_enabled(False)
    req = json.loads(REQ.read_text(encoding="utf-8"))
    start = time.perf_counter(); pred = DecisionPredictor.from_pretrained(PKG, BASE, device=a.device, local_files_only=True); sync(a.device); load_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter(); sync(a.device); out = pred.predict(req, row_batch_size=1, candidate_batch_size=2); sync(a.device); infer_ms = (time.perf_counter() - start) * 1000
    result = {"device": a.device, "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), "load_ms": load_ms, "infer_ms": infer_ms, "output": out, "parameter_devices": sorted({str(x.device) for x in pred.backbone.parameters()}), "head_device": str(next(pred.head.parameters()).device), "backbone_dtypes": sorted({str(x.dtype) for x in pred.backbone.parameters()}), "head_dtype": str(next(pred.head.parameters()).dtype), "finite": all(math.isfinite(float(v)) for v in out["logits"] + out["probabilities"]), "mha_fastpath": False, "compile": False, "mode": "Eager"}
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n"); print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
