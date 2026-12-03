import json,hashlib,statistics,subprocess,shutil,os
from pathlib import Path
B=Path(__file__).resolve().parent; P=B.parents[1]; ROOT=P.parent.parent
cpu=json.loads((B/'cpu.json').read_text()); npu=json.loads((B/'npu.json').read_text()); cc=json.loads((B/'correctness_cpu.json').read_text()); cn=json.loads((B/'correctness_npu.json').read_text()); prof=json.loads((B/'profiling_analysis.json').read_text()); temp=json.loads((B/'temperature_check.json').read_text()); manifest=json.loads((B/'model_manifest.json').read_text())
rows=[]
for a,b in zip(cc['requests'],cn['requests']):
 pa=next(iter(a['output']['answers'].values())); pb=next(iter(b['output']['answers'].values()))
 keys=set(pa.get('probabilities',{}))|set(pb.get('probabilities',{})); diff=max(abs(float(pa.get('probabilities',{}).get(k,0))-float(pb.get('probabilities',{}).get(k,0))) for k in keys)
 rows.append({'index':a['index'],'cpu_choice':a['choice'],'npu_choice':b['choice'],'choice_match':a['choice']==b['choice'],'max_probability_abs_diff':diff,'cpu_finite':a['finite'],'npu_finite':b['finite'],'input_tokens_cpu':a['usage'].get('input_tokens'),'input_tokens_npu':b['usage'].get('input_tokens')})
comparison={'model':'ya9919/sharp-421m-rlcd-200k','revision':manifest['revision'],'requests':rows,'choice_match_count':sum(x['choice_match'] for x in rows),'request_count':len(rows),'finite_cpu':all(x['cpu_finite'] for x in rows),'finite_npu':all(x['npu_finite'] for x in rows),'max_probability_abs_diff':max(x['max_probability_abs_diff'] for x in rows),'numerical_acceptance':'误差已测量，数值验收尚未判定（无模型级阈值）'}
(B/'correctness_comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2))
# trace robust
trace_file=next(B.glob('profiling/**/ASCEND_PROFILER_OUTPUT/trace_view.json'))
try:
 raw=json.loads(trace_file.read_text()); events=raw if isinstance(raw,list) else raw.get('traceEvents',[])
 from collections import Counter
 names=Counter(str(e.get('name','')) for e in events if isinstance(e,dict) and e.get('dur') is not None)
 fallback=sorted({n for n in names if 'fallback' in n.lower()}); h2d=sum(1 for n in names if ('memcpy' in n.lower() or 'copy_' in n.lower()) and ('h2d' in n.lower() or 'host' in n.lower())); d2h=sum(1 for n in names if ('memcpy' in n.lower() or 'copy_' in n.lower()) and ('d2h' in n.lower() or 'device' in n.lower()))
 trace={'events':len(events),'unique_timed_names':len(names),'top_names':names.most_common(30),'fallback_names':fallback,'h2d_event_count':h2d,'d2h_event_count':d2h,'fallback_confidence':'none' if not fallback else 'confirmed'}
except Exception as e: trace={'error':repr(e)}
prof['trace']=trace; (B/'profiling_analysis.json').write_text(json.dumps(prof,ensure_ascii=False,indent=2))
# safetensors metadata
try:
 from safetensors import safe_open
 with safe_open(str(P/'model.safetensors'),framework='pt',device='cpu') as f:
  keys=list(f.keys()); total=sum(f.get_tensor(k).numel() for k in keys); dtypes=sorted({str(f.get_tensor(k).dtype) for k in keys})
except Exception as e: keys=[]; total=None; dtypes=[repr(e)]
# summary
summary={'model':'ya9919/sharp-421m-rlcd-200k','revision':manifest['revision'],'weights':{'sha256':manifest['files']['model.safetensors']['sha256'],'bytes':manifest['files']['model.safetensors']['bytes'],'tensor_count':len(keys),'parameter_elements':total,'storage_dtypes':dtypes},'protocol':{'precision':'BF16 autocast','mode':'Eager','compile':False,'fast':False,'mha_fastpath':False,'cpu_threads':4,'warmup':10,'formal':100,'device':'CPU vs npu:0','request_sha256':manifest['request_sha256']},'cpu':{k:cpu.get(k) for k in ['model_loading_time_ms','e2e_ms_stats','forward_ms_stats','preprocess_ms_stats','postprocess_ms_stats','unattributed_ms_stats','throughput_requests_per_s','formal_completed','outputs_finite','outputs_identical']},'npu':{k:npu.get(k) for k in ['model_loading_time_ms','e2e_ms_stats','forward_ms_stats','preprocess_ms_stats','postprocess_ms_stats','unattributed_ms_stats','throughput_requests_per_s','formal_completed','outputs_finite','outputs_identical']},'speedup':{'e2e_mean':cpu['e2e_ms_stats']['mean']/npu['e2e_ms_stats']['mean'],'forward_mean':cpu['forward_ms_stats']['mean']/npu['forward_ms_stats']['mean']},'correctness':comparison,'temperature':temp,'profiling':{'metadata':json.loads((B/'profiling_metadata.json').read_text()),'analysis':prof},'resources':{'profile_size_bytes':sum(p.stat().st_size for p in (B/'profiling').rglob('*') if p.is_file()),'npu_monitor_samples':len(npu.get('npu_monitor',[]))}}
(B/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps({'e2e_speedup':summary['speedup']['e2e_mean'],'forward_speedup':summary['speedup']['forward_mean'],'choice_match':comparison['choice_match_count'],'max_diff':comparison['max_probability_abs_diff'],'tensor_count':len(keys),'params':total,'trace_events':trace.get('events')},ensure_ascii=False))
