import json, statistics
from pathlib import Path
root=Path(__file__).resolve().parent
cpu=json.loads((root/'cpu.json').read_text()); npu=json.loads((root/'npu.json').read_text())
def phase(d,name): return d['phase_metrics'][name]
def speed(name): return phase(cpu,name)['mean_ms']/phase(npu,name)['mean_ms']
summary={
 'model':'SHARP-322M-MLX','source_model':'ya9919/sharp-322m-mlx','date_utc':'2026-10-27',
 'protocol':{'warmup':10,'formal_repeats':100,'precision':'FP32 runtime compute from FP16 MLX source','mode':'Eager','fast':False,'compile':False,'mha_fastpath_enabled':False,'cpu_threads':4,'request_path':str(Path(__file__).resolve().parents[2]/'example_request.json'),'separate_process_per_device':True,'npu_synchronize_before_after':True},
 'devices':{'cpu':'cpu','npu':'npu:0'},
 'model_loading_time_ms':{'cpu':cpu['model_loading_time_ms'],'npu':npu['model_loading_time_ms']},
 'phase_metrics_ms':{'cpu':{k:phase(cpu,k) for k in ['preprocess_ms','forward_ms','postprocess_ms','e2e_ms']},'npu':{k:phase(npu,k) for k in ['preprocess_ms','forward_ms','postprocess_ms','e2e_ms']}},
 'throughput_req_per_s':{'cpu_e2e':1000/phase(cpu,'e2e_ms')['mean_ms'],'npu_e2e':1000/phase(npu,'e2e_ms')['mean_ms']},
 'speedup_cpu_over_npu':{'e2e_mean':speed('e2e_ms'),'forward_mean':speed('forward_ms'),'preprocess_mean':speed('preprocess_ms'),'postprocess_mean':speed('postprocess_ms')},
 'correctness':{'cpu':cpu['correctness'],'npu':npu['correctness'],'cpu_output':cpu['output'],'npu_output':npu['output'],'cpu_parameter_devices':cpu['parameter_devices'],'npu_parameter_devices':npu['parameter_devices'],'cpu_parameter_dtype':cpu['parameter_dtype'],'npu_parameter_dtype':npu['parameter_dtype']},
 'resource_evidence':{'benchmark_npu_json':str(root/'npu.json'),'profiling_metadata':str(root/'profiling/profile_metadata.json'),'final_resource_check':str(root/'final_resource_check.txt')},
 'profiling':json.loads((root/'profiling_manual_summary.json').read_text()),
 'comparison_native':json.loads((root.parent/'validation_summary.json').read_text())['result_comparisons'],
}
(root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'model_loading_time_ms':summary['model_loading_time_ms'],'e2e_mean_ms':{d:summary['phase_metrics_ms'][d]['e2e_ms']['mean_ms'] for d in ['cpu','npu']},'speedup':summary['speedup_cpu_over_npu'],'throughput':summary['throughput_req_per_s']},ensure_ascii=False,indent=2))
