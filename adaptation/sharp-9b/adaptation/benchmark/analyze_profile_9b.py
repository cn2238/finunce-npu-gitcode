#!/usr/bin/env python3
import csv,json,glob,collections,sqlite3,os
from pathlib import Path
root=Path(__file__).resolve().parent
prof=next(root.glob('profiling/l1_profile/*/ASCEND_PROFILER_OUTPUT'))
def rows(name):
 with (prof/name).open(newline='') as f:return list(csv.DictReader(f))
def num(x):
 try:return float(str(x).strip().replace(',',''))
 except:return 0.0
ops=rows('op_statistic.csv'); kernels=rows('kernel_details.csv'); apis=rows('api_statistic.csv'); steps=rows('step_trace_time.csv')
def aggregate(rs,name,time,count='Count',limit=50):
 d=collections.defaultdict(lambda:[0.0,0])
 for r in rs:
  d[r.get(name,'').strip()][0]+=num(r.get(time,0)); d[r.get(name,'').strip()][1]+=int(num(r.get(count,1))) if count else 1
 return [{'name':n,'total_us':round(v[0],3),'count':v[1],'total_ms':round(v[0]/1000,3)} for n,v in sorted(d.items(),key=lambda kv:kv[1][0],reverse=True)[:limit]]
trace=json.load(open(prof/'trace_view.json')); tev=trace if isinstance(trace,list) else trace.get('traceEvents',[])
trace_dur=collections.defaultdict(float); trace_count=collections.Counter()
for e in tev:
 if not isinstance(e,dict) or 'dur' not in e: continue
 name=str(e.get('name','')); trace_dur[name]+=num(e['dur']); trace_count[name]+=1
npu_events=[e for e in tev if isinstance(e,dict) and ('NpuOp' in str(e.get('cat','')) or 'npu' in str(e.get('cat','')).lower()) and 'dur' in e]
cpu_fallback=[e for e in tev if isinstance(e,dict) and any(x in str(e.get('name','')).lower() for x in ['fallback','cpu_fallback'])]
step_rows=[]
for r in steps:
 step_rows.append({k:num(r.get(k,0)) for k in ['Device_id','Computing','Communication','Free','Stage','Preparing']})
res={'profile_dir':str(prof),'profile_wall_clock_ms':num(trace_dur.get('ProfilerStep#0',0))/1000,'trace_event_count':len(tev),'npu_event_count':len(npu_events),'trace_top_by_duration':[{'name':n,'total_us':round(v,3),'count':trace_count[n],'total_ms':round(v/1000,3)} for n,v in sorted(trace_dur.items(),key=lambda kv:kv[1],reverse=True)[:80]],'fallback_trace_events':len(cpu_fallback),'fallback_trace_examples':[{'name':e.get('name'),'cat':e.get('cat'),'dur_us':e.get('dur')} for e in cpu_fallback[:20]],'steps':{'rows':len(steps),'per_device':step_rows,'sum_computing_ms':sum(x['Computing'] for x in step_rows)/1000,'sum_stage_ms':sum(x['Stage'] for x in step_rows)/1000,'sum_preparing_ms':sum(x['Preparing'] for x in step_rows)/1000,'sum_free_ms':sum(x['Free'] for x in step_rows)/1000,'sum_communication_ms':sum(x['Communication'] for x in step_rows)/1000},'operator_top':aggregate(ops,'OP Type','Total Time(us)'),'matrix_triangular_solve':[r for r in ops if r.get('OP Type')=='MatrixTriangularSolve'],'kernel_top':aggregate(kernels,'Name','Duration(us)',None),'matrix_triangular_kernel':[r for r in kernels if 'MatrixTriangularSolve' in r.get('Name','')],'api_top':aggregate(apis,'API Name','Time(us)'), 'api_total_calls':sum(int(num(r.get('Count',0))) for r in apis)}
# Device count and estimated host APIs
res['api_groups']={'synchronize_ms':sum(num(r.get('Time(us)',0)) for r in apis if 'Synchronize' in r.get('API Name',''))/1000,'set_device_ms':sum(num(r.get('Time(us)',0)) for r in apis if 'SetDevice' in r.get('API Name',''))/1000,'memcpy_ms':sum(num(r.get('Time(us)',0)) for r in apis if 'Memcpy' in r.get('API Name',''))/1000,'kernel_launch_ms':sum(num(r.get('Time(us)',0)) for r in apis if 'Launch' in r.get('API Name','') or 'launch' in r.get('API Name',''))/1000}
# DB schema summary and selected counts
for db in prof.glob('*.db'):
 pass
db=prof/'analysis.db'; res['sqlite']={}
if db.exists():
 con=sqlite3.connect(db); tables=[r[0] for r in con.execute("select name from sqlite_master where type='table'")]; res['sqlite']['tables']=tables; res['sqlite']['size_bytes']=db.stat().st_size; con.close()
(root/'profiling_analysis_custom.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n'); print(json.dumps({'profile_wall_clock_ms':res['profile_wall_clock_ms'],'matrix_triangular_solve':res['matrix_triangular_solve'],'api_groups':res['api_groups'],'fallback_trace_events':res['fallback_trace_events'],'step':res['steps']},ensure_ascii=False,indent=2))
