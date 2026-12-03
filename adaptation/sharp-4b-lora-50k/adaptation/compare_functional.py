import json, math
from pathlib import Path
root=Path(__file__).resolve().parent
cpu=json.loads((root/'functional_cpu.json').read_text()); npu=json.loads((root/'functional_npu.json').read_text())
rows=[]; maxl=0.; maxp=0.; choices=[]
for c,n in zip(cpu['samples'],npu['samples']):
 ld=max(abs(float(a)-float(b)) for a,b in zip(c['output']['logits'],n['output']['logits']))
 pd=max(abs(float(a)-float(b)) for a,b in zip(c['output']['probabilities'],n['output']['probabilities']))
 maxl=max(maxl,ld); maxp=max(maxp,pd)
 rows.append({'sample_id':c['sample_id'],'source_example_id':c['source_example_id'],'max_abs_logit_diff':ld,'max_abs_probability_diff':pd,'cpu_prediction':c['output']['prediction'],'npu_prediction':n['output']['prediction'],'choice_equal':c['output']['prediction']==n['output']['prediction'],'cpu_finite':c['finite'],'npu_finite':n['finite'],'cpu_probability_sum':c['probability_sum'],'npu_probability_sum':n['probability_sum'],'token_length_equal':c['max_token_length']==n['max_token_length'],'token_length':c['max_token_length']})
 choices.append(c['output']['prediction']==n['output']['prediction'])
res={'comparison_rule':'same LoRA adapter and head, tokenizer, request states and candidate order; max absolute CPU/NPU differences; no reference labels because public QA states are omitted','samples':rows,'max_abs_logit_diff':maxl,'max_abs_probability_diff':maxp,'choice_match_rate':sum(choices)/len(choices),'all_choice_equal':all(choices),'all_finite':cpu['all_finite'] and npu['all_finite'],'probability_sum_cpu':all(abs(x['probability_sum']-1)<1e-5 for x in cpu['samples']),'probability_sum_npu':all(abs(x['probability_sum']-1)<1e-5 for x in npu['samples']),'reference_label_available':False,'reference_label_note':'qa_examples.json has reference choices but omits original household states; constructed states are not assigned those labels.'}
(root/'benchmark'/'correctness.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(res,ensure_ascii=False,indent=2))
