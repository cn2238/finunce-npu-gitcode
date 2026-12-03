#!/usr/bin/env python3
"""AscendBridge SHARP-322M adaptation smoke test."""
import argparse, json, os, sys
from pathlib import Path

# This adaptation uses the already validated project Laya installation.
ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    import torch
    device = args.device or ("npu:0" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu")
    if device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(device)
    torch.backends.mha.set_fastpath_enabled(False)
    print(json.dumps({"adaptation":"sharp_322m","device":device,"npu_detected":bool(hasattr(torch,"npu") and torch.npu.is_available()),"dry_run":args.dry_run,"smoke_test":args.smoke_test}, ensure_ascii=False))
    if args.dry_run and not args.smoke_test:
        print("dry-run: hardware path detected; no model execution requested")
        return
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_TORCH", "1")
    sys.path.insert(0, "/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/src/laya")
    from laya.agent import Agent
    request=json.loads((MODEL/"example_request.json").read_text(encoding="utf-8"))
    agent=Agent(str(MODEL),device=device,compile=False,fast=False)
    if device.startswith("npu"): torch.npu.synchronize()
    output=agent.predict(request["state"],request["questions"])
    if device.startswith("npu"): torch.npu.synchronize()
    print(json.dumps({"device_resolved":str(agent.device),"parameter_devices":sorted({str(x.device) for x in agent.model.parameters()}),"dtype":str(next(agent.model.parameters()).dtype),"output":output},ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
