#!/usr/bin/env python3
import argparse,json,math,os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve(); PKG=HERE.parent.parent
sys.path.insert(0,str(PKG/'vendor')); sys.path.insert(0,str(HERE))
from qwen_decision import DecisionPredictor

def sync(spec):
 if str(spec).startswith('npu'):
  import torch
  for value in [x.strip() for x in str(spec).split(',') if x.strip()]:
   try: torch.npu.synchronize(torch.device(value))
   except TypeError: torch.npu.set_device(value); torch.npu.synchronize()

def finite(vals): return all(math.isfinite(float(x)) for x in vals)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--device',required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args(); import torch
 torch.set_num_threads(4); torch.set_num_interop_threads(4)
 if a.device.startswith('npu'):
  import torch_npu; torch.npu.set_device(a.device.split(',')[0])
 torch.backends.mha.set_fastpath_enabled(False)
 req=json.loads((PKG/'example_request.json').read_text())
 pred=DecisionPredictor.from_pretrained(PKG,PKG/'qwen3.5-9b',device=a.device,local_files_only=True)
 hooks=[]; calls={}
 for name,module in pred.backbone.named_modules():
  if 'lora_A' in name or 'lora_B' in name:
   calls[name]=0
   hooks.append(module.register_forward_hook(lambda m,i,o,n=name: calls.__setitem__(n,calls[n]+1)))
 def run(label):
  before=dict(calls); sync(a.device); out=pred.predict(req,row_batch_size=1,candidate_batch_size=2); sync(a.device)
  delta={k:calls[k]-before[k] for k in calls if calls[k]-before[k]}
  return {'label':label,'output':out,'finite':finite(out['logits']+out['probabilities']),'lora_hook_calls':delta,'active_adapter':getattr(pred.backbone,'active_adapter',None),'enabled':getattr(pred.backbone,'active_adapters',None)}
 enabled=run('enabled')
 # The public PEFT context toggles requires_grad on exit.  That is harmless
 # on CPU but rejected for NPU inference tensors, so use the same PEFT layer
 # switch without touching requires_grad and restore every flag explicitly.
 adapter_layers=[m for m in pred.backbone.modules() if hasattr(m,'disable_adapters')]
 old_flags=[bool(m.disable_adapters) for m in adapter_layers]
 for m in adapter_layers: m._disable_adapters=True
 disabled=run('disabled')
 for m,old in zip(adapter_layers,old_flags): m._disable_adapters=old
 restored=run('restored_enabled')
 for h in hooks: h.remove()
 e=enabled['output']; d=disabled['output']; r=restored['output']
 result={'device':a.device,'visible_devices':os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),'adapter_context_api':'PeftModel.disable_adapter','enabled':enabled,'disabled':disabled,'restored_enabled':restored,'max_abs_logit_enabled_disabled':max(abs(float(x)-float(y)) for x,y in zip(e['logits'],d['logits'])),'max_abs_probability_enabled_disabled':max(abs(float(x)-float(y)) for x,y in zip(e['probabilities'],d['probabilities'])),'restored_matches_enabled':max(abs(float(x)-float(y)) for x,y in zip(e['logits'],r['logits'])) < 1e-5,'active_adapter_after':getattr(pred.backbone,'active_adapter',None),'adapter_param_count':sum(p.numel() for n,p in pred.backbone.named_parameters() if 'lora_' in n),'adapter_param_devices':sorted({str(p.device) for n,p in pred.backbone.named_parameters() if 'lora_' in n}),'adapter_param_dtypes':sorted({str(p.dtype) for n,p in pred.backbone.named_parameters() if 'lora_' in n})}
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
