#!/usr/bin/env python3
import json,os,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve(); PKG=HERE.parents[2]; OUT=HERE.parent/'profiling'; VENDOR=PKG/'vendor'
sys.path.insert(0,str(VENDOR)); sys.path.insert(0,str(PKG/'adaptation'))
from qwen_decision import DecisionPredictor,encode_rows,pooled_hidden

DEVICE_SPEC = os.environ.get('SHARP9B_DEVICE_SPEC', 'npu:0,npu:1,npu:2,npu:3')

def sync():
 import torch
 for spec in [x.strip() for x in DEVICE_SPEC.split(',') if x.strip()]:
  try: torch.npu.synchronize(torch.device(spec))
  except TypeError:
   torch.npu.set_device(spec); torch.npu.synchronize()
def one(pred,req):
 import torch
 tokens,counts,max_len=encode_rows([req],pred.tokenizer,pred.config['max_length'])
 flat=[]
 for offset in range(0,tokens['input_ids'].shape[0],2):
  chosen=slice(offset,offset+2); n=int(tokens['attention_mask'][chosen].sum(-1).max())
  batch={k:v[chosen,:n].to(pred.device) for k,v in tokens.items()}
  feat=pooled_hidden(pred.backbone,batch)
  flat.append(pred.head(feat).squeeze(-1))
 logits=torch.cat(flat); probs=logits.softmax(-1); out={'logits':logits.float().cpu().tolist(),'probabilities':probs.float().cpu().tolist(),'prediction':req['candidate_ids'][int(logits.argmax())]}; sync(); return out,max_len

def main():
 import torch,torch_npu
 torch.npu.set_device(DEVICE_SPEC.split(',')[0]); torch.backends.mha.set_fastpath_enabled(False); OUT.mkdir(parents=True,exist_ok=True)
 req=json.loads((PKG/'example_request.json').read_text()); t=time.perf_counter(); pred=DecisionPredictor.from_pretrained(PKG,PKG/'qwen3.5-9b',device=DEVICE_SPEC,local_files_only=True); sync(); load_ms=(time.perf_counter()-t)*1000
 for _ in range(3): one(pred,req)
 prof_dir=OUT/'l1_profile';
 exp=torch_npu.profiler._ExperimentalConfig(aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,profiler_level=torch_npu.profiler.ProfilerLevel.Level1,l2_cache=False)
 prof=torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU],on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),schedule=torch_npu.profiler.schedule(wait=0,warmup=0,active=1,repeat=1),experimental_config=exp,with_stack=False,record_shapes=True,profile_memory=False)
 result={}
 try:
  prof.start(); sync(); t=time.perf_counter(); out,max_len=one(pred,req); sync(); elapsed=(time.perf_counter()-t)*1000; prof.step(); prof.stop(); status='passed'
 except Exception as e:
  status='failed'; elapsed=None; result['error']=repr(e); result['traceback']=traceback.format_exc();
  try: prof.stop()
  except Exception: pass
 result.update({'status':status,'load_ms':load_ms,'profile_elapsed_ms':elapsed,'output':out if status=='passed' else None,'max_tokens':max_len if status=='passed' else None,'profile_dir':str(prof_dir),'visible_devices':os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),'parameter_devices':sorted({str(p.device) for p in pred.backbone.parameters()}),'head_device':str(next(pred.head.parameters()).device),'backbone_dtypes':sorted({str(p.dtype) for p in pred.backbone.parameters()}),'config':{'level':'L1','sync_devices':DEVICE_SPEC.split(','),'activities':['CPU','NPU'],'record_shapes':True,'profile_memory':False,'warmup_requests':3,'profiling_requests':1,'mha_fastpath':False,'device_spec':DEVICE_SPEC}})
 (HERE.parent/'profiling_metadata.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
