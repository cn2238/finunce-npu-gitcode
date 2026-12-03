import csv,json,collections,re
from pathlib import Path
root=Path(__file__).resolve().parent
prof=next(root.glob('profiling/l1_profile/*/ASCEND_PROFILER_OUTPUT'))
def read(name):
 with (prof/name).open(newline='') as f:return list(csv.DictReader(f))
def f(x):
 try:return float(str(x).strip().replace(',',''))
 except:return 0.0
def agg(rows,name_key,time_key,count_key=None,top=30):
 d=collections.defaultdict(lambda:[0.,0])
 for r in rows:
  n=r.get(name_key,'').strip(); d[n][0]+=f(r.get(time_key,0)); d[n][1]+=int(float(r.get(count_key,0))) if count_key and r.get(count_key) else 1
 return [{'name':n,'total_us':round(v[0],3),'count':v[1],'total_ms':round(v[0]/1000,3)} for n,v in sorted(d.items(),key=lambda kv:kv[1][0],reverse=True)[:top]]
ops=read('op_statistic.csv'); kernels=read('kernel_details.csv'); apis=read('api_statistic.csv'); steps=read('step_trace_time.csv')
bydev={}
for r in steps:
 bydev.setdefault(r['Device_id'],[]).append({k:f(r[k]) for k in ['Computing','Communication(Not Overlapped)','Overlapped','Communication','Free','Stage','Bubble','Preparing']})
fallback=json.loads((root/'trace_analysis.json').read_text())
res={'profile_dir':str(prof),'step':{'rows':len(steps),'per_device':bydev,'sum_computing_ms':sum(f(r['Computing']) for r in steps)/1000,'sum_stage_ms':sum(f(r['Stage']) for r in steps)/1000,'communication_ms':sum(f(r['Communication']) for r in steps)/1000,'preparing_ms':sum(f(r['Preparing']) for r in steps)/1000,'free_ms':sum(f(r['Free']) for r in steps)/1000},'operator':{'rows':len(ops),'top':agg(ops,'OP Type','Total Time(us)','Count',40),'matrix_triangular_solve':{'count':sum(int(float(r['Count'])) for r in ops if r['OP Type']=='MatrixTriangularSolve'),'total_ms':sum(f(r['Total Time(us)']) for r in ops if r['OP Type']=='MatrixTriangularSolve')/1000,'devices':{r['Device_id']:{'count':int(float(r['Count'])),'total_ms':f(r['Total Time(us)'])/1000,'core_type':r['Core Type']} for r in ops if r['OP Type']=='MatrixTriangularSolve'}}},'kernel':{'rows':len(kernels),'top':agg(kernels,'Name','Duration(us)',None,40),'matrix_triangular_kernel':agg([r for r in kernels if 'MatrixTriangularSolve' in r.get('Name','')],'Name','Duration(us)',None,10)},'api':{'rows':len(apis),'total_calls':sum(int(float(r.get('Count',0))) for r in apis),'top':agg(apis,'API Name','Time(us)','Count',40),'kernel_launch_ms':sum(f(r['Time(us)']) for r in apis if r['API Name'] in ('launch','aclrtLaunchKernelWithHostArgs'))/1000,'matmul_ms':sum(f(r['Time(us)']) for r in apis if r['API Name']=='aclnnMatmul')/1000,'synchronize_ms':sum(f(r['Time(us)']) for r in apis if 'Synchronize' in r['API Name'])/1000},'fallback':fallback}
(root/'profiling_analysis_custom.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n');print(json.dumps(res,ensure_ascii=False,indent=2))
