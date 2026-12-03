#!/usr/bin/env python3
"""CPU/NPU correctness checks for converted MLX checkpoint."""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[2]; PROJECT=PACKAGE.parent.parent; CHECKPOINT=PACKAGE/'adaptation'/'converted_checkpoint'
sys.path.insert(0,str(PROJECT/'src'/'laya'))
REQUESTS=[json.loads((PACKAGE/'example_request.json').read_text()),
 {"state":{"household":{"income_monthly":5000,"essential_spending":3500,"cash":1500},"event":"A temporary expense reduces cash available this month."},"questions":{"decision01":{"type":"choice","instructions":"Choose the household discretionary spending plan for this month.","criteria":{"A":"Spend 500 while maintaining essential spending.","B":"Spend 250 while maintaining essential spending.","C":"Defer discretionary spending while maintaining essential spending."}}}},
 {"state":"A household earns 12000 monthly, has 45000 cash, and plans a necessary purchase after a temporary medical bill.","questions":{"decision01":{"type":"choice","instructions":"Which funding plan should the household choose?","criteria":{"1":"Pay the full amount in cash","2":"Use a short term loan","3":"Postpone the purchase","4":"Use a credit card"}}}},
 {"state":{"Household":"A family has irregular income, 9000 available cash, and essential spending of 7000.","context":"A one-time repair is required this month."},"questions":{"decision01":{"type":"choice","instructions":"Select the most suitable response.","criteria":{"1":"Pay now","2":"Borrow","3":"Delay"}}}},
 {"state":{"household":"A household must choose among several plans after an unexpected expense.","cash":7000,"income":9000},"questions":{"decision01":{"type":"choice","instructions":"Select the most suitable plan.","criteria":{str(i):f"Plan {i} for managing the expense." for i in range(1,12)}}}}]
def sync(d):
 if d.startswith('npu'): import torch; torch.npu.synchronize()
def finite(v):
 if isinstance(v,dict): return all(finite(x) for x in v.values())
 if isinstance(v,(list,tuple)): return all(finite(x) for x in v)
 if isinstance(v,(int,float)): return math.isfinite(float(v))
 return True
def canon(v): return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--device',required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args(); os.environ.update(USE_TORCH='1',USE_TF='0')
 import torch
 if a.device.startswith('npu'):
  import torch_npu; torch.npu.set_device(a.device)
 torch.set_num_threads(4); torch.backends.mha.set_fastpath_enabled(False)
 from laya.agent import Agent
 t=time.perf_counter(); agent=Agent(str(CHECKPOINT),device=a.device,fast=False,compile=False); sync(a.device); load_ms=(time.perf_counter()-t)*1000
 rows=[]; amp=torch.autocast(device_type='cpu' if a.device=='cpu' else 'npu',dtype=torch.bfloat16)
 for i,req in enumerate(REQUESTS):
  sync(a.device); t=time.perf_counter()
  with torch.no_grad(),amp: out=agent.predict(req['state'],req['questions'])
  sync(a.device); ans=next(iter(out.get('answers',{}).values()),{}); c=canon(out)
  rows.append({'index':i,'output':out,'choice':ans.get('choice'),'probabilities':ans.get('probabilities'),'finite':finite(out),'elapsed_ms':(time.perf_counter()-t)*1000,'output_sha256':hashlib.sha256(c.encode()).hexdigest()})
 payload={'model':'ya9919/sharp-421m-3rounds-mlx','revision':'39ab3086ddf9069bc0cc1e06c767bb9cfa18870f','device':a.device,'precision':'BF16 autocast','mha_fastpath':False,'load_ms':load_ms,'parameter_devices':sorted({str(p.device) for p in agent.model.parameters()}),'parameter_dtype':str(next(agent.model.parameters()).dtype),'requests':rows,'all_finite':all(x['finite'] for x in rows),'hashes_stable':len({x['output_sha256'] for x in rows})==len(rows)}
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n'); print(json.dumps({'device':a.device,'choices':[x['choice'] for x in rows],'finite':payload['all_finite']},ensure_ascii=False))
if __name__=='__main__': main()
