import json,math
from pathlib import Path
root=Path(__file__).resolve().parents[2]; b=root/'adaptation'
paths={'cpu_smoke':b/'cpu_smoke_threads4.json','npu_smoke':b/'npu_multichip_smoke.json','cpu_benchmark':b/'benchmark/cpu.json','npu_benchmark':b/'benchmark/npu.json'}
d={k:json.loads(p.read_text()) for k,p in paths.items() if p.exists()}
def out(x): return x.get('output',x.get('output_last'))
co=out(d['cpu_smoke']); no=out(d['npu_smoke'])
maxlog=max(abs(a-b) for a,b in zip(co['logits'],no['logits'])); maxprob=max(abs(a-b) for a,b in zip(co['probabilities'],no['probabilities']))
formal=[]
for k in ['cpu_benchmark','npu_benchmark']:
 if k in d:
  r=d[k]; formal.append({'name':k,'requested':r['formal_requested'],'completed':r['formal_completed'],'all_finite':all(x['finite'] for x in r['raw_records']),'choices':sorted(set(x['output']['prediction'] for x in r['raw_records']))})
res={'method':'max absolute CPU/NPU difference over same synthetic request; exact choice equality; finite checks','cpu_choice':co['prediction'],'npu_choice':no['prediction'],'choice_equal':co['prediction']==no['prediction'],'cpu_logits':co['logits'],'npu_logits':no['logits'],'max_abs_logit_diff':maxlog,'max_abs_probability_diff':maxprob,'cpu_prob_sum':sum(co['probabilities']),'npu_prob_sum':sum(no['probabilities']),'finite_cpu_smoke':all(math.isfinite(float(x)) for x in co['logits']+co['probabilities']),'finite_npu_smoke':all(math.isfinite(float(x)) for x in no['logits']+no['probabilities']),'formal':formal,'reference_label_available':False,'reference_label_note':'qa_examples.json omits original state; constructed state has no valid ground-truth label'}
(root/'adaptation/benchmark/correctness.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(res,ensure_ascii=False,indent=2))
