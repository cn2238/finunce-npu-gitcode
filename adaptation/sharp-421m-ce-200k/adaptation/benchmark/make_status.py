import json
from pathlib import Path
B=Path(__file__).resolve().parent; AD=Path('/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_ce_200k')
cc=json.loads((B/'correctness_comparison.json').read_text()); cpu=json.loads((B/'cpu.json').read_text()); npu=json.loads((B/'npu.json').read_text())
status={'status':'completed','model':'ya9919/sharp-421m-ce-200k','revision':'cac34f4da673f83ffd146ff30df605b27637a6f4','stages':{
'discovery':{'status':'passed','source':'AscendBridge get_model_info.py via hf-mirror API; fixed revision','artifact':str(B/'ascendbridge_discovery.json'),'parameters':421293830},
'dry_run':{'status':'passed','device':'npu:0','npu_detected':True,'log':str(AD/'output.txt')},
'smoke_test':{'status':'passed','cpu':str(AD/'smoke_cpu.log'),'npu':str(AD/'smoke_npu.log'),'precision':'BF16 autocast','mode':'Eager','fast_path':False,'compile':False},
'correctness':{'status':'completed','requests':5,'choice_match':cc['choice_match_count'],'finite_cpu':cc['finite_cpu'],'finite_npu':cc['finite_npu'],'max_probability_abs_diff':cc['max_probability_abs_diff'],'numerical_acceptance':'not_judged_no_model_threshold','artifact':str(B/'correctness_comparison.json'),'model_load_validation':str(B/'model_load_validation.json')},
'benchmark':{'status':'passed','formal_contract':'10 warmup + 100 formal per device','cpu_formal_completed':cpu['formal_completed'],'npu_formal_completed':npu['formal_completed'],'artifacts':[str(B/'cpu.json'),str(B/'npu.json'),str(B/'summary.json')],'request_sha256':json.loads((B/'model_manifest.json').read_text())['request_sha256']},
'profiling':{'status':'passed','level':'L1','separate_process':True,'artifact':str(B/'profiling_metadata.json'),'analysis':str(B/'profiling_analysis.json'),'raw_dir':str(B/'profiling')}}
}
status['limitations']=['Target repository has no example_request.json; benchmark uses unchanged copy from models/sharp-421m-rlcd-200k/example_request.json, recorded by hash.','Legacy release model_id is ya9919/laya-finance-matched-sft-continued-200k; fixed repository identity is ya9919/sharp-421m-ce-200k.','BF16 autocast is used while loaded parameters are float32; this follows native release metadata.','choice:11+ raw temperature 0.10058280825614929 is clamped by unchanged runtime to 0.5.','No model-level numerical threshold or complete household labels were provided; numerical acceptance and task accuracy are not judged.','No other user or system process was terminated.']
(AD/'.status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
print(json.dumps({'status':'completed','cpu':cpu['formal_completed'],'npu':npu['formal_completed']}))
