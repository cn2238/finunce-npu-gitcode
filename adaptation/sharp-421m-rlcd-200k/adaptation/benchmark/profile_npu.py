#!/usr/bin/env python3
"""Independent L1 torch_npu profile with explicit wall-clock boundaries."""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
from pathlib import Path
PACKAGE = Path(__file__).resolve().parents[2]
PROJECT = PACKAGE.parent.parent
sys.path.insert(0, str(PROJECT / 'src' / 'laya'))
def sync():
    import torch; torch.npu.synchronize()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--profile-dir',type=Path,required=True)
    a=ap.parse_args(); os.environ.setdefault('USE_TORCH','1'); os.environ.setdefault('USE_TF','0'); os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    import torch, torch_npu
    torch.set_num_threads(4)
    try: torch.set_num_interop_threads(4)
    except RuntimeError: pass
    torch.npu.set_device('npu:0'); torch.backends.mha.set_fastpath_enabled(False)
    from laya.agent import Agent
    req=json.loads((PACKAGE/'example_request.json').read_text())
    load_start=time.perf_counter(); agent=Agent(str(PACKAGE),device='npu:0',compile=False,fast=False); sync(); load_ms=(time.perf_counter()-load_start)*1000
    warm_start=time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type='npu',dtype=torch.bfloat16):
        for _ in range(3):
            sync(); agent.predict(req['state'],req['questions']); sync()
    warm_ms=(time.perf_counter()-warm_start)*1000
    if a.profile_dir.exists():
        for p in a.profile_dir.iterdir():
            if p.is_dir(): shutil.rmtree(p)
            else: p.unlink()
    a.profile_dir.mkdir(parents=True,exist_ok=True)
    exp=torch_npu.profiler._ExperimentalConfig(aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization, profiler_level=torch_npu.profiler.ProfilerLevel.Level1, l2_cache=False)
    init_start=time.perf_counter()
    prof=torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU], on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(a.profile_dir)), schedule=torch_npu.profiler.schedule(wait=0,warmup=0,active=1,repeat=1), experimental_config=exp, with_stack=False, record_shapes=True, profile_memory=False)
    init_ms=(time.perf_counter()-init_start)*1000
    start_call=time.perf_counter(); prof.start(); started_ms=(time.perf_counter()-start_call)*1000
    active_start=time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type='npu',dtype=torch.bfloat16):
        sync(); out=agent.predict(req['state'],req['questions']); sync()
    active_ms=(time.perf_counter()-active_start)*1000
    step_start=time.perf_counter(); prof.step(); step_ms=(time.perf_counter()-step_start)*1000
    stop_start=time.perf_counter(); prof.stop(); stop_ms=(time.perf_counter()-stop_start)*1000
    wall_ms=(time.perf_counter()-init_start)*1000
    meta={'model':'ya9919/sharp-421m-rlcd-200k','revision':'77bea118927a359325b12d9da20deb339a628900','device':'npu:0','precision':'BF16 autocast','mode':'Eager','compile':False,'fast':False,'mha_fastpath':False,'warmup':3,'active_steps':1,'activities':['CPU','NPU'],'profiler_level':'L1','record_shapes':True,'profile_memory':False,'model_loading_time_ms':load_ms,'warmup_total_ms':warm_ms,'profiler_init_ms':init_ms,'profiler_start_ms':started_ms,'active_request_wall_ms':active_ms,'profiler_step_ms':step_ms,'profiler_stop_export_ms':stop_ms,'profiling_session_wall_ms':wall_ms,'timing_note':'active_request_wall_ms is synchronized request interval; profiling_session_wall_ms includes profiler init/start/step/stop/export and must not be used as benchmark latency','output':out,'parameter_devices':sorted({str(p.device) for p in agent.model.parameters()}),'parameter_dtype':str(next(agent.model.parameters()).dtype)}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(meta,ensure_ascii=False,indent=2)); print(json.dumps({'profile_dir':str(a.profile_dir),'active_request_ms':active_ms,'session_ms':wall_ms,'choice':next(iter(out['answers'].values())).get('choice')},ensure_ascii=False))
if __name__=='__main__': main()
