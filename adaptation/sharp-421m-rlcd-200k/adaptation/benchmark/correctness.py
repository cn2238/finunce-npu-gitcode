#!/usr/bin/env python3
"""CPU/NPU correctness comparison using several valid synthetic requests."""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
from contextlib import nullcontext

PACKAGE = Path(__file__).resolve().parents[2]
PROJECT = PACKAGE.parent.parent
sys.path.insert(0, str(PROJECT / "src" / "laya"))

REQUESTS = [
    json.loads((PACKAGE / "example_request.json").read_text()),
    {"state": {"household": {"income_monthly": 5000, "essential_spending": 3500, "cash": 1500}, "event": "A temporary expense reduces cash available this month."},
     "questions": {"decision01": {"type": "choice", "instructions": "Choose the household discretionary spending plan for this month.", "criteria": {"A": "Spend 500 while maintaining essential spending.", "B": "Spend 250 while maintaining essential spending.", "C": "Defer discretionary spending while maintaining essential spending."}}}},
    {"state": "A household earns 12000 monthly, has 45000 cash, and plans a necessary purchase after a temporary medical bill.",
     "questions": {"decision01": {"type": "choice", "instructions": "Which funding plan should the household choose?", "criteria": {"1": "Pay the full amount in cash", "2": "Use a short term loan", "3": "Postpone the purchase", "4": "Use a credit card"}}}},
    {"state": {"Household": "A family has irregular income, 9000 available cash, and essential spending of 7000.", "context": "A one-time repair is required this month."},
     "questions": {"decision01": {"type": "choice", "instructions": "Select the most suitable response.", "criteria": {"1": "Pay now", "2": "Borrow", "3": "Delay"}}}},
    {"state": {"household": "A household must choose among several plans after an unexpected expense.", "cash": 7000, "income": 9000},
     "questions": {"decision01": {"type": "choice", "instructions": "Select the most suitable plan.", "criteria": {str(i): f"Plan {i} for managing the expense." for i in range(1, 12)}}}},
]

def sync(device):
    if device.startswith("npu"):
        import torch; torch.npu.synchronize()

def finite(v):
    try:
        if isinstance(v, dict): return all(finite(x) for x in v.values())
        if isinstance(v, list): return all(finite(x) for x in v)
        if isinstance(v, (int, float)): return math.isfinite(float(v))
        return True
    except Exception: return False

def context(device):
    import torch
    return torch.autocast(device_type="cpu" if device == "cpu" else "npu", dtype=torch.bfloat16)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--device", required=True); ap.add_argument("--output", type=Path, required=True)
    a=ap.parse_args(); os.environ.setdefault("USE_TORCH","1"); os.environ.setdefault("USE_TF","0")
    import torch
    if a.device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(a.device.split(",")[0])
    torch.set_num_threads(4); torch.backends.mha.set_fastpath_enabled(False)
    from laya.agent import Agent
    load=time.perf_counter(); agent=Agent(str(PACKAGE),device=a.device,compile=False,fast=False); sync(a.device)
    rows=[]
    for idx, req in enumerate(REQUESTS):
        with torch.no_grad(), context(a.device):
            sync(a.device); start=time.perf_counter(); out=agent.predict(req["state"],req["questions"]); sync(a.device)
        answers=out.get("answers",{}); ans=next(iter(answers.values()),{})
        rows.append({"index":idx,"request":req,"output":out,"choice":ans.get("choice"),"finite":finite(out),"elapsed_ms":(time.perf_counter()-start)*1000,
                     "usage":out.get("usage"),"token_ids_sha256":None})
    result={"model":"ya9919/sharp-421m-rlcd-200k","revision":"77bea118927a359325b12d9da20deb339a628900","device":a.device,"precision":"BF16 autocast","mha_fastpath":False,"load_ms":(time.perf_counter()-load)*1000,"parameter_devices":sorted({str(p.device) for p in agent.model.parameters()}),"parameter_dtype":str(next(agent.model.parameters()).dtype),"requests":rows}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({"device":a.device,"choices":[r["choice"] for r in rows],"finite":all(r["finite"] for r in rows)},ensure_ascii=False))

if __name__=='__main__': main()
