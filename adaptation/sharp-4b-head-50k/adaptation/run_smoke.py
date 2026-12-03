#!/usr/bin/env python3
import argparse,json,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; PKG=HERE.parent; BASE=PKG/'qwen3.5-4b-base'; REQ=PKG/'example_request.json'
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(PKG/'vendor'))
from qwen_decision import DecisionPredictor
def main():
 p=argparse.ArgumentParser(); p.add_argument('--device',default='cpu'); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
 import torch
 if a.device.startswith('npu'):
  import torch_npu; torch.npu.set_device(a.device.split(',')[0]); device_spec=a.device; device=torch.device(a.device.split(',')[0])
 else: device_spec='cpu'; device=torch.device('cpu')
 torch.backends.mha.set_fastpath_enabled(False)
 t=time.perf_counter(); pred=DecisionPredictor.from_pretrained(PKG,BASE,device=device_spec,local_files_only=True); load_ms=(time.perf_counter()-t)*1000
 req=json.loads(REQ.read_text())
 if a.device.startswith('npu'): torch.npu.synchronize()
 t=time.perf_counter(); out=pred.predict(req)
 if a.device.startswith('npu'): torch.npu.synchronize()
 infer_ms=(time.perf_counter()-t)*1000
 import math
 result={'device':a.device,'load_ms':load_ms,'infer_ms':infer_ms,'output':out,'parameter_devices':sorted({str(x.device) for x in pred.backbone.parameters()}), 'head_device':str(next(pred.head.parameters()).device),'backbone_dtypes':sorted({str(x.dtype) for x in pred.backbone.parameters()}),'head_dtype':str(next(pred.head.parameters()).dtype),'finite':all(math.isfinite(float(v)) for v in out['logits']+out['probabilities'])}
 a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
