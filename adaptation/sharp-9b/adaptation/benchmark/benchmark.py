#!/usr/bin/env python3
"""Independent CPU/NPU benchmark for SHARP 9B LoRA 200k candidate scoring."""
from __future__ import annotations
import argparse,json,math,os,statistics,time,traceback
from pathlib import Path
import sys
HERE=Path(__file__).resolve(); PKG=HERE.parents[2]; REQ=PKG/'example_request.json'; VENDOR=PKG/'vendor'
sys.path.insert(0,str(VENDOR)); sys.path.insert(0,str(PKG/'adaptation'))
from qwen_decision import DecisionPredictor, encode_rows, pooled_hidden

def sync(device_spec):
 import torch
 if str(device_spec).startswith('npu'):
  specs=[x.strip() for x in str(device_spec).split(',') if x.strip()]
  for spec in specs:
   try: torch.npu.synchronize(torch.device(spec))
   except TypeError:
    torch.npu.set_device(spec); torch.npu.synchronize()

def finite_obj(x):
 if isinstance(x,(float,int)): return math.isfinite(float(x))
 if isinstance(x,list): return all(finite_obj(v) for v in x)
 return True

def run_once(pred,req,row_batch_size,candidate_batch_size,device_spec):
 import torch
 sync(device_spec); e2e0=time.perf_counter();
 t0=time.perf_counter(); tokens,counts,max_len=encode_rows([req],pred.tokenizer,pred.config['max_length']); sync(device_spec); prep_ms=(time.perf_counter()-t0)*1000
 t1=time.perf_counter(); flat=[]
 with torch.inference_mode():
  for offset in range(0,tokens['input_ids'].shape[0],candidate_batch_size):
   chosen=slice(offset,offset+candidate_batch_size)
   batch_length=int(tokens['attention_mask'][chosen].sum(-1).max())
   batch={k:v[chosen,:batch_length].to(pred.device) for k,v in tokens.items()}
   sync(device_spec); feat=pooled_hidden(pred.backbone,batch)
   if pred.config['method']=='head_only': feat=feat.to(torch.bfloat16).float()
   flat.append(pred.head(feat).squeeze(-1))
 sync(device_spec); forward_ms=(time.perf_counter()-t1)*1000
 t2=time.perf_counter(); logits=torch.cat(flat); finite=bool(torch.isfinite(logits).all())
 probs=logits.softmax(dim=-1); choice=int(logits.argmax());
 logits_cpu=logits.detach().float().cpu().tolist(); probs_cpu=probs.detach().float().cpu().tolist(); sync(device_spec)
 post_ms=(time.perf_counter()-t2)*1000
 out={'qid':req['qid'],'candidate_ids':list(req['candidate_ids']),'logits':logits_cpu,'probabilities':probs_cpu,'prediction_index':choice,'prediction':req['candidate_ids'][choice]}
 return {'preprocess_ms':prep_ms,'forward_ms':forward_ms,'postprocess_ms':post_ms,'e2e_ms':(time.perf_counter()-e2e0)*1000,'max_tokens':max_len,'candidate_count':len(req['candidate_ids']),'finite':finite and finite_obj(out),'output':out}

def stats(vals):
 vals=sorted(float(x) for x in vals); n=len(vals)
 def pct(p):
  if n==1:return vals[0]
  idx=(n-1)*p; lo=int(idx); hi=min(lo+1,n-1); return vals[lo]+(vals[hi]-vals[lo])*(idx-lo)
 return {'count':n,'mean_ms':statistics.mean(vals),'std_ms':statistics.stdev(vals) if n>1 else 0.0,'p50_ms':pct(.50),'p95_ms':pct(.95),'min_ms':vals[0],'max_ms':vals[-1],'total_ms':sum(vals),'throughput_req_per_s':1000.0/statistics.mean(vals)}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--device',required=True); ap.add_argument('--iterations',type=int,default=100); ap.add_argument('--warmup',type=int,default=10); ap.add_argument('--row-batch-size',type=int,default=1); ap.add_argument('--candidate-batch-size',type=int,default=2); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--tag',default='benchmark'); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--progress-output',type=Path,default=None); a=ap.parse_args()
 import torch
 torch.set_num_threads(a.threads); torch.set_num_interop_threads(a.threads)
 if a.device.startswith('npu'):
  import torch_npu
  torch.npu.set_device(a.device.split(',')[0])
 torch.backends.mha.set_fastpath_enabled(False)
 req=json.loads(REQ.read_text(encoding='utf-8'))
 load0=time.perf_counter(); pred=DecisionPredictor.from_pretrained(PKG,PKG/'qwen3.5-9b',device=a.device,local_files_only=True); sync(a.device); load_ms=(time.perf_counter()-load0)*1000
 warm=[]; errors=[]
 for i in range(a.warmup):
  try: warm.append(run_once(pred,req,a.row_batch_size,a.candidate_batch_size,a.device))
  except Exception as e: errors.append({'phase':'warmup','index':i,'error':repr(e),'traceback':traceback.format_exc()}); break
 formal=[]
 for i in range(a.iterations):
  try:
   rec=run_once(pred,req,a.row_batch_size,a.candidate_batch_size,a.device); rec['iteration']=i; formal.append(rec)
   if not rec['finite']: errors.append({'phase':'formal','index':i,'error':'nonfinite output'})
  except Exception as e:
   errors.append({'phase':'formal','index':i,'error':repr(e),'traceback':traceback.format_exc()}); break
  print(json.dumps({'tag':a.tag,'iteration':i+1,'requested':a.iterations,'e2e_ms':rec['e2e_ms'],'forward_ms':rec['forward_ms'],'prediction':rec['output']['prediction'],'finite':rec['finite']},ensure_ascii=False), flush=True)
  if a.progress_output and ((i + 1) % 5 == 0 or i + 1 == a.iterations):
   a.progress_output.parent.mkdir(parents=True, exist_ok=True)
   a.progress_output.write_text(json.dumps({'tag':a.tag,'device_spec':a.device,'formal_completed':len(formal),'formal_requested':a.iterations,'last_record':rec,'errors':errors},ensure_ascii=False,indent=2)+'\n')
 def ag(key): return stats([r[key] for r in formal]) if formal else None
 result={'tag':a.tag,'device_spec':a.device,'resolved_input_device':str(pred.device),'visible_devices':os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),'warmup_requested':a.warmup,'warmup_completed':len(warm),'formal_requested':a.iterations,'formal_completed':len(formal),'model_loading_ms':load_ms,'stage_stats':{k:ag(k) for k in ['preprocess_ms','forward_ms','postprocess_ms','e2e_ms']},'raw_records':formal,'warmup_records':warm,'errors':errors,'config':{'row_batch_size':a.row_batch_size,'candidate_batch_size':a.candidate_batch_size,'candidate_count':len(req['candidate_ids']),'max_length':pred.config['max_length'],'qid':req['qid'],'request_source':str(REQ),'mha_fastpath':False,'mode':'Eager','attention_implementation':pred.config.get('attention_implementation'),'backbone_dtype':str(next(pred.backbone.parameters()).dtype),'head_dtype':str(next(pred.head.parameters()).dtype),'torch_num_threads':torch.get_num_threads(),'torch_num_interop_threads':torch.get_num_interop_threads(),'sync_devices':[x.strip() for x in a.device.split(',')] if a.device.startswith('npu') else ['cpu']},'parameter_devices':sorted({str(p.device) for p in pred.backbone.parameters()}),'head_device':str(next(pred.head.parameters()).device),'backbone_dtypes':sorted({str(p.dtype) for p in pred.backbone.parameters()}),'head_dtype':str(next(pred.head.parameters()).dtype),'output_last':formal[-1]['output'] if formal else (warm[-1]['output'] if warm else None)}
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n'); print(json.dumps({k:result[k] for k in ['tag','device_spec','warmup_completed','formal_completed','model_loading_ms','stage_stats','parameter_devices','head_device','errors']},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
