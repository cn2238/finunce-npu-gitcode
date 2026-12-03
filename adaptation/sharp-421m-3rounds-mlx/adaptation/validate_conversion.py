#!/usr/bin/env python3
"""Validate MLX key remapping, finiteness, strict Laya load, and native identity."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import torch
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
MODEL=HERE.parent
CONVERTED=HERE/'converted_checkpoint'
PROJECT=MODEL.parent.parent
sys.path.insert(0,str(PROJECT/'src'/'laya'))

def sha(p):
 h=hashlib.sha256();
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()

def map_key(k):
 for old,new in (("act_head.layers.0.","act_head.0."),("act_head.layers.2.","act_head.2."),("scorer.layers.","scorer."),(".self_attn.in_proj.weight",".self_attn.in_proj_weight"),(".self_attn.in_proj.bias",".self_attn.in_proj_bias")): k=k.replace(old,new)
 return k

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
 source=load_file(str(MODEL/'model.safetensors')); converted=load_file(str(CONVERTED/'model.safetensors'))
 native=load_file(str(MODEL.parent/'sharp-421m-3rounds'/'model.safetensors'))
 mapped={map_key(k):v for k,v in source.items()}
 max_conv=0.; max_native=0.; mism=[]; native_mism=[]
 for k,v in source.items():
  nk=map_key(k)
  if nk not in converted or tuple(converted[nk].shape)!=tuple(v.shape): mism.append({'source':k,'converted':nk,'reason':'missing_or_shape'})
  else: max_conv=max(max_conv,float((converted[nk].float()-v.float()).abs().max().item()))
  if nk not in native: native_mism.append({'source':k,'native':nk,'reason':'missing'})
  else:
   d=float((native[nk].float()-v.float()).abs().max().item()); max_native=max(max_native,d)
   if d != 0: native_mism.append({'source':k,'native':nk,'max_abs_diff':d})
 # Strict runtime construction is the authoritative key check.
 from laya.agent import Agent
 agent=Agent(str(CONVERTED),device='cpu',compile=False,fast=False)
 model_keys=set(agent.model.state_dict().keys()); weight_keys=set(converted.keys())
 payload={
  'model':'ya9919/sharp-421m-3rounds-mlx','revision':'39ab3086ddf9069bc0cc1e06c767bb9cfa18870f',
  'source_sha256':sha(MODEL/'model.safetensors'),'converted_sha256':sha(CONVERTED/'model.safetensors'),
  'source_tensor_count':len(source),'converted_tensor_count':len(converted),'parameter_elements':sum(v.numel() for v in source.values()),
  'source_dtypes':sorted({str(v.dtype) for v in source.values()}),'converted_dtypes':sorted({str(v.dtype) for v in converted.values()}),
  'source_all_finite':all(bool(torch.isfinite(v).all()) for v in source.values()),'converted_all_finite':all(bool(torch.isfinite(v).all()) for v in converted.values()),
  'conversion_max_abs_diff':max_conv,'conversion_mismatches':mism,'native_3rounds_max_abs_diff':max_native,'native_3rounds_mismatches':native_mism,
  'model_state_key_count':len(model_keys),'missing_keys':sorted(model_keys-weight_keys),'unexpected_keys':sorted(weight_keys-model_keys),
  'strict_load':'passed (Agent construction and key sets complete)','loaded_parameter_devices':sorted({str(p.device) for p in agent.model.parameters()}),'loaded_parameter_dtype':str(next(agent.model.parameters()).dtype),
  'identity':'MLX 3-rounds tensors are elementwise identical to native 3-rounds after key remapping' if not native_mism else 'not identical'
 }
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(payload,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
