#!/usr/bin/env python3
"""SHARP-322M fixed-request CPU/NPU Eager benchmark."""
import argparse, hashlib, json, os, re, statistics, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "sharp-322m"
REQUEST = MODEL / "example_request.json"

def npu_sync():
    import torch
    if hasattr(torch, "npu"): torch.npu.synchronize()

def npu_mem(index=0):
    import torch
    free, total = torch.npu.mem_get_info(index)
    return {"free_mib": free/2**20, "total_mib": total/2**20, "used_mib": (total-free)/2**20}

def npu_smi_raw():
    try:
        p=subprocess.run(["npu-smi","info"],text=True,capture_output=True,timeout=10,check=False)
        return p.returncode,p.stdout+p.stderr
    except Exception as exc: return -1,repr(exc)

def target_smi_line(raw,index):
    pat=re.compile(r"^\|\s*%d\s+Ascend910\b.*$"%index)
    return next((x.strip() for x in raw.splitlines() if pat.match(x)),None)

class NpuMonitor:
    def __init__(self,index,interval=1.0):
        self.index=index; self.interval=interval; self.samples=[]; self.stop=threading.Event()
        self.thread=threading.Thread(target=self._run,daemon=True)
    def start(self): self.thread.start()
    def _run(self):
        while not self.stop.is_set():
            ts=time.time(); rc,raw=npu_smi_raw(); row={"time":ts,"returncode":rc,"target_row":target_smi_line(raw,self.index)}
            try: row["runtime_mem"]=npu_mem(self.index)
            except Exception as exc: row["runtime_mem_error"]=repr(exc)
            self.samples.append(row); self.stop.wait(self.interval)
    def finish(self): self.stop.set(); self.thread.join(timeout=12)

def sync_for(device):
    if device.startswith("npu"): npu_sync()

def canonical(obj): return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"))

def run(args):
    os.environ.setdefault("USE_TF","0"); os.environ.setdefault("USE_TORCH","1"); os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    sys.path.insert(0,str(ROOT/"src"/"laya"))
    import torch
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
        if not torch.npu.is_available(): raise RuntimeError("torch.npu unavailable")
        torch.npu.set_device(args.device)
    torch.set_num_threads(args.cpu_threads); torch.backends.mha.set_fastpath_enabled(args.mha_fastpath)
    request=json.loads(REQUEST.read_text(encoding="utf-8"))
    smi_start=monitor=None
    if args.device.startswith("npu"):
        rc,raw=npu_smi_raw(); smi_start={"returncode":rc,"target_row":target_smi_line(raw,args.npu_index),"raw":raw}
    load_t=time.perf_counter()
    from laya.agent import Agent
    agent=Agent(str(MODEL),device=args.device,compile=False,fast=False); sync_for(args.device)
    load_ms=(time.perf_counter()-load_t)*1000
    if agent.device.type != torch.device(args.device).type: raise RuntimeError(f"resolved {agent.device}")
    param_devices=sorted({str(p.device) for p in agent.model.parameters()}); param_dtype=str(next(agent.model.parameters()).dtype)
    if param_dtype != "torch.float32": raise RuntimeError(param_dtype)
    if args.device.startswith("npu"): monitor=NpuMonitor(args.npu_index); monitor.start()
    warm=[]
    for _ in range(args.warmup):
        sync_for(args.device); t=time.perf_counter(); agent.predict(request["state"],request["questions"]); sync_for(args.device); warm.append((time.perf_counter()-t)*1000)
    lats=[]; outputs=[]
    for _ in range(args.repeats):
        sync_for(args.device); t=time.perf_counter(); out=agent.predict(request["state"],request["questions"]); sync_for(args.device); lats.append((time.perf_counter()-t)*1000); outputs.append(canonical(out))
    if monitor: monitor.finish()
    smi_end=baseline=None
    if args.device.startswith("npu"):
        rc,raw=npu_smi_raw(); smi_end={"returncode":rc,"target_row":target_smi_line(raw,args.npu_index),"raw":raw}; baseline=npu_mem(args.npu_index)
    s=sorted(lats); rank=(len(s)-1)*.95; lo=int(rank); hi=min(lo+1,len(s)-1); p95=s[lo]+(s[hi]-s[lo])*(rank-lo)
    result={"model":"SHARP-322M","model_path":str(MODEL),"request_path":str(REQUEST),"device_requested":args.device,"device_resolved":str(agent.device),"precision":"FP32","mode":"Eager","transformer_fast_path":bool(args.mha_fastpath),"compile":False,"cpu_threads":torch.get_num_threads(),"warmup_count":args.warmup,"repeats":args.repeats,"model_loading_time_ms":load_ms,"warmup_latency_ms":warm,"mean_latency_ms":statistics.mean(lats),"p50_latency_ms":statistics.median(lats),"p95_latency_ms":p95,"min_latency_ms":min(lats),"max_latency_ms":max(lats),"throughput_requests_per_s":1000/statistics.mean(lats),"latencies_ms":lats,"output_sha256":hashlib.sha256(outputs[0].encode()).hexdigest(),"outputs_identical":len(set(outputs))==1,"output":json.loads(outputs[0]),"parameter_devices":param_devices,"parameter_dtype":param_dtype,"mha_fastpath_enabled":torch.backends.mha.get_fastpath_enabled()}
    if args.device.startswith("npu"): result.update({"npu_index":args.npu_index,"npu_runtime_mem_after":baseline,"npu_smi_start":smi_start,"npu_smi_end":smi_end,"npu_monitor_samples":monitor.samples if monitor else []})
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("device_resolved","transformer_fast_path","model_loading_time_ms","mean_latency_ms","p50_latency_ms","p95_latency_ms","throughput_requests_per_s","outputs_identical")},ensure_ascii=False))

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--device",required=True); ap.add_argument("--mha-fastpath",action="store_true"); ap.add_argument("--npu-index",type=int,default=0); ap.add_argument("--warmup",type=int,default=10); ap.add_argument("--repeats",type=int,default=100); ap.add_argument("--cpu-threads",type=int,default=4); ap.add_argument("--output",type=Path,required=True); run(ap.parse_args())
