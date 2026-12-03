#!/usr/bin/env python3
"""Summarize CANN/torch_npu CSV and trace evidence without mixing benchmark timing."""
from __future__ import annotations
import csv, json, re, sqlite3, sys
from collections import Counter, defaultdict
from pathlib import Path

def rows(path):
    with path.open(newline='',encoding='utf-8-sig',errors='ignore') as f: return list(csv.DictReader(f))
def num(row,*names):
    for n in names:
        for k,v in row.items():
            if k.lower().replace(' ','_')==n.lower().replace(' ','_'):
                try:return float(str(v).replace(',',''))
                except: pass
    return 0.0
def main():
    root=Path(sys.argv[1]); out=Path(sys.argv[2])
    files=sorted(root.rglob('*'))
    op=next((p for p in files if p.name=='kernel_details.csv'),None)
    step=next((p for p in files if p.name=='step_trace_time.csv'),None)
    task=next((p for p in files if p.name=='task_time.csv'),None)
    trace=next((p for p in files if p.name=='trace_view.json'),None)
    summary={'profile_root':str(root),'files':[str(p.relative_to(root)) for p in files if p.is_file()],'kernel_details':None,'step_trace':None,'task_time':None,'trace':None,'sqlite':[]}
    if op:
        rs=rows(op); groups=defaultdict(lambda:[0,0.0])
        for r in rs:
            name=r.get('Kernel Name') or r.get('KernelName') or r.get('Name') or r.get('kernel_name') or '<unknown>'
            d=num(r,'Duration(us)','Duration','duration(us)','duration'); groups[name][0]+=1; groups[name][1]+=d
        top=sorted(({'name':k,'count':v[0],'total_us':v[1],'mean_us':v[1]/v[0]} for k,v in groups.items()),key=lambda x:x['total_us'],reverse=True)
        summary['kernel_details']={'rows':len(rs),'unique_names':len(groups),'total_duration_us':sum(x['total_us'] for x in top),'top_by_total':top[:20]}
    if step:
        rs=rows(step); summary['step_trace']={'rows':len(rs),'rows_sample':rs[:5]}
    if task:
        rs=rows(task); cnt=Counter((r.get('Task Type') or r.get('TaskType') or r.get('Type') or '<unknown>') for r in rs); summary['task_time']={'rows':len(rs),'task_type_counts':dict(cnt)}
    if trace:
        try:
            data=json.loads(trace.read_text()); events=data.get('traceEvents',data if isinstance(data,list) else []); names=Counter(); fallback=[]; h2d=d2h=0
            for e in events:
                n=str(e.get('name','')); dur=e.get('dur');
                if dur is not None: names[n]+=1
                low=n.lower()
                if 'fallback' in low: fallback.append(n)
                if 'memcpy' in low or 'copy_' in low:
                    if 'h2d' in low or 'host' in low: h2d+=1
                    if 'd2h' in low or 'device' in low: d2h+=1
            summary['trace']={'events':len(events),'top_names':names.most_common(30),'fallback_names':sorted(set(fallback)),'h2d_event_count':h2d,'d2h_event_count':d2h}
        except Exception as exc: summary['trace']={'error':repr(exc)}
    for db in [p for p in files if p.name.endswith('.db') or p.name in ('cluster.db','analysis.db','ascend_pytorch_profiler.db')]:
        try:
            c=sqlite3.connect(str(db)); tables=[r[0] for r in c.execute("select name from sqlite_master where type='table'")]; c.close(); summary['sqlite'].append({'path':str(db.relative_to(root)),'tables':tables})
        except Exception as exc: summary['sqlite'].append({'path':str(db.relative_to(root)),'error':repr(exc)})
    out.write_text(json.dumps(summary,ensure_ascii=False,indent=2)); print(json.dumps({'kernel_details':bool(op),'step_trace':bool(step),'trace':bool(trace),'sqlite_count':len(summary['sqlite'])},ensure_ascii=False))
if __name__=='__main__': main()
