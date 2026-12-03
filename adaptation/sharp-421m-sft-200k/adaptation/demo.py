#!/usr/bin/env python3
"""AscendBridge entry point for ya9919/sharp-421m-sft-200k."""
import argparse, json, os, sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parents[3]
sys.path.insert(0, str(PROJECT / 'src' / 'laya'))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dry-run',action='store_true'); p.add_argument('--smoke-test',action='store_true'); p.add_argument('--device',default=None); a=p.parse_args()
    import torch
    npu=bool(hasattr(torch,'npu') and torch.npu.is_available()); device=a.device or ('npu:0' if npu else 'cpu')
    if device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.set_device(device.split(',')[0])
    torch.backends.mha.set_fastpath_enabled(False)
    info={'adaptation':'sharp_421m_sft_200k','model':'ya9919/sharp-421m-sft-200k','revision':'e911ddb292bf94fedfddf24af40a1f8192b714c2','device':device,'npu_detected':npu,'dry_run':a.dry_run,'smoke_test':a.smoke_test,'precision':'BF16 autocast','mode':'Eager','fast_path':False,'compile':False,'package':str(PACKAGE)}
    print(json.dumps(info,ensure_ascii=False))
    if a.dry_run and not a.smoke_test:
        print('dry-run: hardware path detected; no weight loading requested'); return
    req=json.loads((PACKAGE/'example_request.json').read_text()); from laya.agent import Agent
    import time
    start=time.perf_counter(); agent=Agent(str(PACKAGE),device=device,compile=False,fast=False)
    if device.startswith('npu'): torch.npu.synchronize()
    load_ms=(time.perf_counter()-start)*1000
    with torch.no_grad(), torch.autocast(device_type='cpu' if device=='cpu' else 'npu',dtype=torch.bfloat16):
        if device.startswith('npu'): torch.npu.synchronize()
        out=agent.predict(req['state'],req['questions'])
        if device.startswith('npu'): torch.npu.synchronize()
    print(json.dumps({'device_resolved':str(agent.device),'parameter_devices':sorted({str(x.device) for x in agent.model.parameters()}),'parameter_dtype':str(next(agent.model.parameters()).dtype),'load_ms':load_ms,'output':out},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
