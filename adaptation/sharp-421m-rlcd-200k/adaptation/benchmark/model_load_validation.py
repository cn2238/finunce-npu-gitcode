import json, hashlib, sys, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; PROJECT=ROOT.parent.parent
sys.path.insert(0,str(PROJECT/'src'/'laya'))
import torch
from safetensors import safe_open
from laya.agent import Agent
weights_path=ROOT/'model.safetensors'
with safe_open(str(weights_path),framework='pt',device='cpu') as f:
    keys=list(f.keys()); dtypes=sorted({str(f.get_tensor(k).dtype) for k in keys}); finite=True; elems=0
    for k in keys:
        t=f.get_tensor(k); elems += t.numel(); finite = finite and bool(torch.isfinite(t).all())
agent=Agent(str(ROOT),device='cpu',compile=False,fast=False)
model_keys=set(agent.model.state_dict().keys()); weight_keys=set(keys)
result={'model':'ya9919/sharp-421m-rlcd-200k','revision':'77bea118927a359325b12d9da20deb339a628900','weights_path':str(weights_path),'sha256':hashlib.sha256(weights_path.read_bytes()).hexdigest(),'tensor_count':len(keys),'parameter_elements':elems,'storage_dtypes':dtypes,'all_storage_finite':finite,'model_state_keys':len(model_keys),'missing_keys':sorted(model_keys-weight_keys),'unexpected_keys':sorted(weight_keys-model_keys),'strict_load':'passed (laya Agent uses self.model.load_state_dict(weights, strict=True))','loaded_parameter_devices':sorted({str(p.device) for p in agent.model.parameters()}),'loaded_parameter_dtype':str(next(agent.model.parameters()).dtype)}
(ROOT/'adaptation'/'benchmark'/'model_load_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({'tensor_count':len(keys),'elements':elems,'finite':finite,'missing':len(result['missing_keys']),'unexpected':len(result['unexpected_keys']),'strict_load':result['strict_load']},ensure_ascii=False))
