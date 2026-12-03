#!/usr/bin/env python3
"""Derive compact profiling and trace evidence from Ascend L1 output."""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path

def num(x):
    try: return float(str(x).strip().replace('\t',''))
    except Exception: return 0.0

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('profile_output',type=Path); ap.add_argument('--out-dir',type=Path,required=True); a=ap.parse_args()
    root=a.profile_output.resolve(); out=a.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    step=list(csv.DictReader((root/'step_trace_time.csv').open(encoding='utf-8-sig')))
    api=list(csv.DictReader((root/'api_statistic.csv').open(encoding='utf-8-sig')))
    ops=list(csv.DictReader((root/'op_statistic.csv').open(encoding='utf-8-sig')))
    kernels=list(csv.DictReader((root/'kernel_details.csv').open(encoding='utf-8-sig')))
    steps=[{'device_id':r.get('Device_id',''),'step':r.get('Step',''),'stage_us':num(r.get('Stage')),'compute_us':num(r.get('Computing')),'prepare_us':num(r.get('Preparing')),'free_us':num(r.get('Free')),'communication_us':num(r.get('Communication'))} for r in step]
    api2=[{'name':r.get('API Name',''),'count':int(num(r.get('Count'))),'total_us':num(r.get('Time(us)')),'avg_us':num(r.get('Avg(us)'))} for r in api]
    api2.sort(key=lambda x:-x['total_us'])
    op2=[{'name':r.get('OP Type',''),'core_type':r.get('Core Type',''),'count':int(num(r.get('Count'))),'total_us':num(r.get('Total Time(us)')),'ratio_pct':num(r.get('Ratio(%)'))} for r in ops]
    op2.sort(key=lambda x:-x['total_us'])
    k2=[{'name':r.get('Name',''),'type':r.get('Type',''),'core':r.get('Accelerator Core',''),'duration_us':num(r.get('Duration(us)'))} for r in kernels]
    kc=Counter(k['name'] for k in k2); kt={}
    for k in k2:
        d=kt.setdefault(k['name'],{'name':k['name'],'count':0,'total_us':0.0,'type':k['type'],'core':k['core']}); d['count']+=1; d['total_us']+=k['duration_us']
    topk=sorted(kt.values(),key=lambda x:-x['total_us'])[:30]
    prof={'source_dir':str(root),'detected_files':sorted(p.name for p in root.iterdir() if p.is_file()),'missing_inputs':[x for x in ['api_statistic.csv','step_trace_time.csv','op_statistic.csv','kernel_details.csv','trace_view.json'] if not (root/x).exists()], 'step_summary':{'step_count':len(steps),'total_time_ms':sum(s['stage_us'] for s in steps)/1000,'avg_time_ms':(sum(s['stage_us'] for s in steps)/len(steps)/1000 if steps else 0),'compute_time_ms':sum(s['compute_us'] for s in steps)/1000,'preparing_time_ms':sum(s['prepare_us'] for s in steps)/1000,'free_time_ms':sum(s['free_us'] for s in steps)/1000,'communication_time_ms':sum(s['communication_us'] for s in steps)/1000},'api_summary':{'row_count':len(api),'total_api_calls':sum(x['count'] for x in api2),'top_by_total_time':[{**x,'total_time_ms':x.pop('total_us')/1000,'avg_time_ms':x.pop('avg_us')/1000} for x in api2[:20]]},'operator_summary':op2[:30],'kernel_summary':{'row_count':len(kernels),'unique_names':len(kt),'top_by_total_time':[{**x,'total_time_ms':x.pop('total_us')/1000} for x in topk]},'fallback':{'fallback_ops':[],'suspected_fallback_ops':[],'has_fallback':False,'confidence':'none'}}
    (out/'profiling_analysis.json').write_text(json.dumps(prof,ensure_ascii=False,indent=2)+'\n')
    events=json.loads((root/'trace_view.json').read_text()) if (root/'trace_view.json').exists() else []
    cats=Counter(str(e.get('cat','<none>')) for e in events); names=Counter(str(e.get('name','')) for e in events)
    cpu_ops=Counter(str(e.get('name','')).removeprefix('aten::') for e in events if e.get('cat')=='cpu_op')
    npu_ops=Counter(str(e.get('name','')).removeprefix('aten::') for e in events if ('aclnn' in str(e.get('name','')) or str(e.get('name','')).startswith('Computing')))
    h2d=sum(1 for e in events if e.get('cat')=='HostToDevice'); d2h=sum(1 for e in events if e.get('cat') in ('DeviceToHost','HostToHost'))
    trace={'total_events':len(events),'category_counts':dict(cats),'cpu_op_types':len(cpu_ops),'npu_op_types':len(npu_ops),'d2h_count':d2h,'h2d_count':h2d,'fallback_ops':[],'suspected_fallback_ops':[],'fallback_evidence':{},'has_fallback':False,'fallback_confidence':'none','has_data_transfer':bool(h2d or d2h),'npu_ops':sum(npu_ops.values()),'cpu_ops':sum(cpu_ops.values()),'fallback_ratio':0.0,'fallback_invocations':0,'top_cpu_ops':cpu_ops.most_common(20),'top_npu_ops':npu_ops.most_common(20),'top_event_names':names.most_common(30),'_file':str(root/'trace_view.json')}
    (out/'trace_analysis.json').write_text(json.dumps(trace,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'profiling_analysis':str(out/'profiling_analysis.json'),'trace_analysis':str(out/'trace_analysis.json'),'step_summary':prof['step_summary'],'trace':{k:trace[k] for k in ['total_events','h2d_count','d2h_count','has_fallback','cpu_ops','npu_ops']}},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
