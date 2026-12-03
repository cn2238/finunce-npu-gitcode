import json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'model_manifest.json').read_text())
cpu=json.loads((root/'cpu.json').read_text()); npu=json.loads((root/'npu.json').read_text()); corr=json.loads((root/'correctness.json').read_text())
def add_stability(d):
 outs=d['raw_records']; vals=[r['output']['prediction'] for r in outs]; base=outs[0]['output']
 d['stability']={'unique_choices':sorted(set(vals)),'all_choices_same':len(set(vals))==1,'all_finite':all(r['finite'] for r in outs),'formal_count':len(vals),'max_logit_drift_vs_first':max(max(abs(float(a)-float(b)) for a,b in zip(x['output']['logits'],base['logits'])) for x in outs),'max_probability_drift_vs_first':max(max(abs(float(a)-float(b)) for a,b in zip(x['output']['probabilities'],base['probabilities'])) for x in outs)}
 return d
add_stability(cpu); add_stability(npu)
summary={
 'model':'ya9919/sharp-4b','alias':'SHARP-4B／FinQ，LoRA-200k','package_revision':manifest['package_revision'],'method':'lora',
 'protocol':{'backbone':'BF16','decision_head':'FP32','normalized_feature':'FP32','attention':'SDPA','mode':'Eager','compile':False,'mha_fastpath':False,'warmup':10,'formal':20,'request_sha256':manifest['request_sha256'],'candidate_count':2,'row_batch_size':1,'candidate_batch_size':2,'max_length':2048},
 'topology':{'cpu':'cpu, intra-op=4, inter-op=4','npu':'ASCEND_RT_VISIBLE_DEVICES=0,1; logical npu:0,npu:1; text layers split with selected CPU offload; visual CPU/meta offload','single_chip':'not attempted due persistent high HBM and prior head-only capacity evidence'},
 'cpu':{'loading_ms':cpu['model_loading_ms'],'formal_completed':cpu['formal_completed'],'errors':cpu['errors'],'stage_stats':cpu['stage_stats'],'stability':cpu['stability']},
 'npu':{'loading_ms':npu['model_loading_ms'],'formal_completed':npu['formal_completed'],'errors':npu['errors'],'stage_stats':npu['stage_stats'],'stability':npu['stability']},
 'speedup':{'forward_mean_cpu_div_npu':cpu['stage_stats']['forward_ms']['mean_ms']/npu['stage_stats']['forward_ms']['mean_ms'],'e2e_mean_cpu_div_npu':cpu['stage_stats']['e2e_ms']['mean_ms']/npu['stage_stats']['e2e_ms']['mean_ms'],'throughput_npu_div_cpu':npu['stage_stats']['e2e_ms']['throughput_req_per_s']/cpu['stage_stats']['e2e_ms']['throughput_req_per_s']},
 'correctness':corr,'adapter_diagnostic':{'cpu':'../adapter_diagnostic_cpu.json','npu':'../adapter_diagnostic_npu.json'},
 'profiling':json.loads((root/'profiling_metadata.json').read_text()),'profiling_analysis':json.loads((root/'profiling_analysis_custom.json').read_text()),'trace_analysis':json.loads((root/'trace_analysis.json').read_text()),
 'historical_references':{'sharp_4b_head_50k':{'cpu_e2e_ms':15106.811583098024,'npu_e2e_ms':1012.2161088883877,'formal':100},'sharp_4b_head_200k':{'cpu_e2e_ms':14966.016,'npu_e2e_ms':1014.580,'formal':100},'sharp_4b_lora_50k':{'cpu_e2e_ms':14932.271,'npu_e2e_ms':1609.511,'formal':100}}
}
(root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
corr['formal_repeat_stability']={'cpu':cpu['stability'],'npu':npu['stability']}; corr['numeric_rule']='No universal tolerance was assumed from prior model; report max absolute CPU/NPU differences and require finite outputs, probability sum within 1e-5, token length equality, and choice equality.'
(root/'correctness.json').write_text(json.dumps(corr,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'cpu_e2e':cpu['stage_stats']['e2e_ms']['mean_ms'],'npu_e2e':npu['stage_stats']['e2e_ms']['mean_ms'],'forward_speedup':summary['speedup']['forward_mean_cpu_div_npu'],'e2e_speedup':summary['speedup']['e2e_mean_cpu_div_npu'],'choice_match':corr['choice_match_rate']},ensure_ascii=False,indent=2))
