#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
HERE=Path(__file__).resolve(); PKG=HERE.parents[2]; VENDOR=PKG/'vendor'
sys.path.insert(0,str(VENDOR)); sys.path.insert(0,str(PKG/'adaptation'))
from qwen_decision import DecisionPredictor, text_model

def sync(spec):
 import torch
 if str(spec).startswith('npu'):
  for value in [x.strip() for x in str(spec).split(',') if x.strip()]:
   try: torch.npu.synchronize(torch.device(value))
   except TypeError: torch.npu.set_device(value); torch.npu.synchronize()
def devs(x):
 import torch
 out=[]
 if isinstance(x,torch.Tensor): return [str(x.device)]
 if isinstance(x,(list,tuple)):
  for y in x: out += devs(y)
 elif isinstance(x,dict):
  for y in x.values(): out += devs(y)
 return sorted(set(out))
def main():
 import argparse, torch
 ap=argparse.ArgumentParser(); ap.add_argument('--device',default='npu:0,npu:1,npu:2,npu:3'); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
 torch.set_num_threads(4); torch.set_num_interop_threads(4); torch.npu.set_device(a.device.split(',')[0]); torch.backends.mha.set_fastpath_enabled(False)
 req=json.loads((PKG/'example_request.json').read_text()); pred=DecisionPredictor.from_pretrained(PKG,PKG/'qwen3.5-9b',device=a.device,local_files_only=True)
 text=text_model(pred.backbone); records={}; handles=[]
 for i,layer in enumerate(text.layers):
  name=f'model.language_model.layers.{i}'
  params=sorted(set(str(p.device) for p in layer.parameters()))
  records[name]={'parameter_devices':params}
  handles.append(layer.register_forward_hook(lambda module, inputs, output, n=name: records[n].update({'input_devices':devs(inputs),'output_devices':devs(output),'calls':records[n].get('calls',0)+1})))
 sync(a.device); t=time.perf_counter(); out=pred.predict(req,row_batch_size=1,candidate_batch_size=2); sync(a.device)
 for h in handles: h.remove()
 result={'device_spec':a.device,'visible_devices':os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),'elapsed_ms':(time.perf_counter()-t)*1000,'prediction':out,'layers':records,'embedding_parameter_devices':sorted(set(str(p.device) for p in text.embed_tokens.parameters())),'norm_parameter_devices':sorted(set(str(p.device) for p in text.norm.parameters())),'head_device':str(next(pred.head.parameters()).device),'hf_device_map':getattr(pred.backbone,'hf_device_map',None)}
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n'); print(json.dumps({'elapsed_ms':result['elapsed_ms'],'prediction':out['prediction'],'layer_summary':{k:v for k,v in records.items()}},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
