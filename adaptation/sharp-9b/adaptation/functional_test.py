#!/usr/bin/env python3
import argparse, json, math, os, sys, time
from pathlib import Path
HERE=Path(__file__).resolve(); PKG=HERE.parent.parent
sys.path.insert(0, str(PKG/'vendor')); sys.path.insert(0, str(HERE))
from qwen_decision import DecisionPredictor

def sync(spec):
    if str(spec).startswith('npu'):
        import torch
        for value in [x.strip() for x in str(spec).split(',') if x.strip()]:
            try: torch.npu.synchronize(torch.device(value))
            except TypeError: torch.npu.set_device(value); torch.npu.synchronize()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',required=True); ap.add_argument('--input',type=Path,required=True); ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); import torch
    torch.set_num_threads(4); torch.set_num_interop_threads(4)
    if a.device.startswith('npu'):
        import torch_npu
        torch.npu.set_device(a.device.split(',')[0])
    torch.backends.mha.set_fastpath_enabled(False)
    rows=json.loads(a.input.read_text())
    t=time.perf_counter(); pred=DecisionPredictor.from_pretrained(PKG, PKG/'qwen3.5-9b', device=a.device, local_files_only=True); sync(a.device); load_ms=(time.perf_counter()-t)*1000
    t=time.perf_counter(); outputs=[]
    for row in rows:
        sync(a.device); t0=time.perf_counter(); out=pred.predict(row, row_batch_size=1, candidate_batch_size=2); sync(a.device)
        rec={'sample_id':row['sample_id'],'source_example_id':row['source_example_id'],'qid':row['qid'],'token_lengths':None,'candidate_count':len(row['candidate_ids']),'output':out,'finite':all(math.isfinite(float(x)) for x in out['logits']+out['probabilities']),'probability_sum':sum(out['probabilities']),'elapsed_ms':(time.perf_counter()-t0)*1000,'reference_choice':None}
        # Obtain exact per-candidate token lengths without changing inference.
        from qwen_decision import encode_rows
        _,_,mx=encode_rows([row],pred.tokenizer,pred.config['max_length']); rec['max_token_length']=mx
        outputs.append(rec)
    result={'device':a.device,'visible_devices':os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),'load_ms':load_ms,'samples':outputs,'all_finite':all(x['finite'] for x in outputs),'all_probability_sums_close':all(abs(x['probability_sum']-1)<1e-5 for x in outputs),'fast_path':False,'compile':False,'mode':'Eager','precision':{'backbone':str(next(pred.backbone.parameters()).dtype),'head':str(next(pred.head.parameters()).dtype)},'parameter_devices':sorted({str(p.device) for p in pred.backbone.parameters()}),'head_device':str(next(pred.head.parameters()).device),'input':str(a.input)}
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
