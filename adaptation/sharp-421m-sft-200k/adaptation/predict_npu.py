#!/usr/bin/env python3
"""Run the target native SHARP-421M SFT-200k checkpoint through Laya."""
import argparse, json, os, sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = Path(__file__).resolve().parents[3]
REQUEST = PACKAGE / "example_request.json"
sys.path.insert(0, str(PROJECT / "src" / "laya"))

def sync(device):
    import torch
    if str(device).startswith("npu"):
        torch.npu.synchronize()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device', default='npu:0')
    p.add_argument('--output', type=Path)
    p.add_argument('--bf16', action='store_true')
    a=p.parse_args()
    os.environ.setdefault('USE_TF','0'); os.environ.setdefault('USE_TORCH','1')
    import torch
    if a.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.set_device(a.device.split(',')[0])
    torch.backends.mha.set_fastpath_enabled(False)
    request=json.loads(REQUEST.read_text())
    from laya.agent import Agent
    load_t=__import__('time').perf_counter()
    agent=Agent(str(PACKAGE), device=a.device, compile=False, fast=False)
    sync(a.device)
    load_ms=(__import__('time').perf_counter()-load_t)*1000
    ctx = torch.autocast(device_type='cpu' if a.device=='cpu' else 'npu', dtype=torch.bfloat16) if a.bf16 else __import__('contextlib').nullcontext()
    sync(a.device)
    with torch.no_grad(), ctx:
        out=agent.predict(request['state'], request['questions'])
    sync(a.device)
    result={'model':'ya9919/sharp-421m-sft-200k','device_requested':a.device,'device_resolved':str(agent.device),'precision':'BF16 autocast' if a.bf16 else 'FP32','mha_fastpath_enabled':torch.backends.mha.get_fastpath_enabled(),'compile':False,'fast':False,'model_loading_time_ms':load_ms,'parameter_devices':sorted({str(x.device) for x in agent.model.parameters()}),'parameter_dtype':str(next(agent.model.parameters()).dtype),'agent_dtype':str(agent.dtype),'output':out}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if a.output:
      a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
