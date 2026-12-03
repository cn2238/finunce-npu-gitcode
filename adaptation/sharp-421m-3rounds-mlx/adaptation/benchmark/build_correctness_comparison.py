import json,math
from pathlib import Path
B=Path(__file__).resolve().parent
c=json.loads((B/'correctness_cpu.json').read_text()); n=json.loads((B/'correctness_npu.json').read_text())
rows=[]
for x,y in zip(c['requests'],n['requests']):
 cp=x.get('probabilities') or {}; np=y.get('probabilities') or {}; keys=sorted(set(cp)|set(np)); diffs=[abs(float(cp.get(k,0))-float(np.get(k,0))) for k in keys]
 rows.append({'index':x['index'],'cpu_choice':x.get('choice'),'npu_choice':y.get('choice'),'choice_match':x.get('choice')==y.get('choice'),'cpu_finite':x['finite'],'npu_finite':y['finite'],'max_probability_abs_diff':max(diffs or [0]),'cpu_output_sha256':x['output_sha256'],'npu_output_sha256':y['output_sha256'],'probabilities_cpu':cp,'probabilities_npu':np})
out={'model':'ya9919/sharp-421m-3rounds-mlx','revision':'39ab3086ddf9069bc0cc1e06c767bb9cfa18870f','request_count':len(rows),'choice_match_count':sum(r['choice_match'] for r in rows),'finite_cpu':c['all_finite'],'finite_npu':n['all_finite'],'max_probability_abs_diff':max(r['max_probability_abs_diff'] for r in rows),'requests':rows}
(B/'correctness_comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(out,ensure_ascii=False,indent=2))
