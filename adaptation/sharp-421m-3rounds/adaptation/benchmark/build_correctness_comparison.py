import json, math
from pathlib import Path
B=Path(__file__).resolve().parent
cpu=json.loads((B/'correctness_cpu.json').read_text()); npu=json.loads((B/'correctness_npu.json').read_text())
rows=[]
for a,b in zip(cpu['requests'],npu['requests']):
    pa=next(iter(a['output']['answers'].values()),{}); pb=next(iter(b['output']['answers'].values()),{})
    keys=set(pa.get('probabilities',{}))|set(pb.get('probabilities',{}))
    diffs=[abs(float(pa.get('probabilities',{}).get(k,0))-float(pb.get('probabilities',{}).get(k,0))) for k in keys]
    rows.append({'index':a['index'],'cpu_choice':a['choice'],'npu_choice':b['choice'],'choice_match':a['choice']==b['choice'],'max_probability_abs_diff':max(diffs) if diffs else 0.0,'cpu_finite':a['finite'],'npu_finite':b['finite'],'cpu_elapsed_ms':a['elapsed_ms'],'npu_elapsed_ms':b['elapsed_ms'],'input_tokens_cpu':a.get('usage',{}).get('input_tokens'),'input_tokens_npu':b.get('usage',{}).get('input_tokens')})
result={'model':'ya9919/sharp-421m-3rounds','revision':'fa5e89a1de123ae8e064bdc836eecd6d7b631fc5','requests':rows,'choice_match_count':sum(x['choice_match'] for x in rows),'request_count':len(rows),'finite_cpu':all(x['cpu_finite'] for x in rows),'finite_npu':all(x['npu_finite'] for x in rows),'max_probability_abs_diff':max(x['max_probability_abs_diff'] for x in rows),'numerical_acceptance':'误差已测量，数值验收尚未判定（无模型级阈值）'}
(B/'correctness_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)); print(json.dumps(result,ensure_ascii=False,indent=2))
