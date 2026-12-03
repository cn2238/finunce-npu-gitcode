#!/usr/bin/env python3
from __future__ import annotations
import json, math, shutil
from pathlib import Path
B=Path(__file__).resolve().parent; PACKAGE=B.parents[1]; PROJECT=PACKAGE.parent.parent
load=lambda n: json.loads((B/n).read_text())
cpu=load('cpu.json'); npu=load('npu.json');
def norm(d):
    if 'e2e_ms_stats' in d: return d
    return {'model_loading_time_ms':d['model_loading_time_ms'],'formal_completed':d['formal_repeats'],'e2e_ms_stats':{k.replace('_ms',''):v for k,v in d['phase_metrics']['e2e_ms'].items()},'forward_ms_stats':{k.replace('_ms',''):v for k,v in d['phase_metrics']['forward_ms'].items()},'preprocess_ms_stats':{k.replace('_ms',''):v for k,v in d['phase_metrics']['preprocess_ms'].items()},'postprocess_ms_stats':{k.replace('_ms',''):v for k,v in d['phase_metrics']['postprocess_ms'].items()},'unattributed_ms_stats':{'mean':d['phase_metrics']['e2e_ms']['mean_ms']-d['phase_metrics']['preprocess_ms']['mean_ms']-d['phase_metrics']['forward_ms']['mean_ms']-d['phase_metrics']['postprocess_ms']['mean_ms']},'throughput_requests_per_s':1000.0/d['phase_metrics']['e2e_ms']['mean_ms'],'outputs_finite':d['correctness']['all_result_finite'],'outputs_identical':d['correctness']['outputs_identical']}
cn=norm(cpu); nn=norm(npu); corr=load('correctness_comparison.json'); val=load('../validation.json'); manifest=load('model_manifest.json'); env=load('environment.json'); meta=load('profiling/profile_metadata.json') if (B/'profiling/profile_metadata.json').exists() else load('profiling_metadata.json'); prof=load('profiling_analysis.json'); trace=load('trace_analysis.json'); manual=load('profiling_manual_summary.json'); temp=load('temperature_check.json')
cs=cn['e2e_ms_stats']; ns=nn['e2e_ms_stats']; cf=cn['forward_ms_stats']; nf=nn['forward_ms_stats']
e2e=cs['mean']/ns['mean']; fwd=cf['mean']/nf['mean']; tp=nn['throughput_requests_per_s']/cn['throughput_requests_per_s']
profile_size=sum(p.stat().st_size for p in (B/'profiling').rglob('*') if p.is_file())
hist_native=json.loads((PROJECT/'models/sharp-421m-3rounds/adaptation/benchmark/summary.json').read_text())
hist_mlx=json.loads((PROJECT/'models/sharp-421m-mlx/adaptation/benchmark/summary.json').read_text())
hist_421={'cpu':9370.36,'npu':29.27,'speedup':320.17,'precision':'FP32','source':'models/sharp-421m/reports/benchmark_20261027.md'}
summary={'model':'ya9919/sharp-421m-3rounds-mlx','revision':manifest['revision'],'model_identity':'FinL three-rounds MLX checkpoint; converted to native PyTorch Laya','weights':val,'protocol':{'precision':'BF16 autocast','mode':'Eager','fast':False,'compile':False,'mha_fastpath':False,'cpu_threads':4,'warmup':10,'formal':100,'request_sha256':manifest['request_sha256']},'environment':{k:env.get(k) for k in ['timestamp_utc','executable','torch','torch_npu','npu_count','npu_name','platform']},'correctness':corr,'cpu':cn,'npu':nn,'speedup':{'e2e_mean':e2e,'forward_mean':fwd,'throughput_ratio':tp},'profiling':{'metadata':meta,'analysis':prof,'trace_analysis':trace,'manual_summary':manual,'profile_size_bytes':profile_size},'temperature':temp,'historical':{'native_3rounds':hist_native,'sharp_421m_mlx_fp32':hist_mlx,'sharp_421m_fp32':hist_421},'limits':['MLX runtime was not used on Ascend; benchmark uses converted PyTorch checkpoint.','No model-level numerical acceptance threshold was available; measured errors remain unjudged.','Historical timings were collected under different resource load and precision where stated.']}
(B/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
def f(x,n=3): return '—' if x is None else f'{float(x):.{n}f}'
def pct(x): return f'{float(x)*100:.1f}%'
# resource values from runtime mem snapshots
m0=npu.get('npu_runtime_mem_before',{}); m1=npu.get('npu_runtime_mem_after',{})
ops=prof.get('op_summary',{}).get('top_by_total_time',[])[:8]
kernels=manual.get('top_kernels',[])[:8]
report=f'''# SHARP-421M-3rounds-MLX AscendBridge 适配、CPU/NPU Benchmark 与 L1 Profiling

测试日期：2026-10-30 UTC  
模型：`ya9919/sharp-421m-3rounds-mlx`  
固定 revision：`{manifest['revision']}`  
产物目录：`models/sharp-421m-3rounds-mlx/adaptation/benchmark/`

## 结论

本轮完成 MLX checkpoint 下载、参数名转换、AscendBridge dry-run、CPU/NPU smoke、正确性验证、CPU/NPU Benchmark 和独立 L1 Profiling。原始 MLX 权重保持不变；Ascend 上执行的是转换后的原生 PyTorch Laya Agent。转换只做容器键名映射，206 个张量与 native `sharp-421m-3rounds` 权重逐元素一致，转换前后最大绝对差为 0，严格加载 missing/unexpected 均为 0。

在固定 `example_request.json`、BF16 autocast、Eager、10 次 warmup + 100 次 formal 条件下，CPU E2E 平均延迟为 **{cs['mean']:.3f} ms**，NPU 为 **{ns['mean']:.3f} ms**，E2E 加速比为 **{e2e:.3f}×**；纯 forward 加速比为 **{fwd:.3f}×**。CPU/NPU 各 100 次均成功，结果 finite 且每台设备内部 hash 稳定。5 个正确性请求 choice 一致率为 **{corr['choice_match_count']}/{corr['request_count']}**，最大 probability 绝对误差为 **{corr['max_probability_abs_diff']:.4f}**；没有模型级阈值，因此数值验收保持未判定。

## 模型身份与转换

| 项目 | 真实值 |
|---|---|
| Hugging Face 模型 | `{{manifest['model_id']}}` |
| revision | `{{manifest['revision']}}` |
| 原始权重 SHA-256 | `{{val['source_sha256']}}` |
| 转换权重 SHA-256 | `{{val['converted_sha256']}}` |
| 张量/参数元素 | `{{val['source_tensor_count']}} / {{val['parameter_elements']:,}}` |
| MLX 存储 dtype | `{{', '.join(val['source_dtypes'])}}` |
| Laya 加载 dtype | `{{val['loaded_parameter_dtype']}}` |
| 映射最大绝对差 | `{{val['conversion_max_abs_diff']}}` |
| native 3-rounds 对齐 | `{{'通过，max diff=0' if not val['native_3rounds_mismatches'] else '不通过'}}` |
| 参数加载 | `{{val['strict_load']}}` |
| MLX runtime | 未使用；Ascend 执行转换后的 PyTorch checkpoint |

`mlx_config.json` 保留 `dtype=float16`；`rl_agent_config.json` 的 `max_len`、`head_max_len`、temperature 等未被其他 checkpoint 覆盖。温度检查没有 warning，原始及有效 temperature 均保留在 `temperature_check.json`。

## 环境与方法

| 项目 | 实际值 |
|---|---|
| Python | `{{env.get('executable')}}` |
| PyTorch / torch_npu | `{{env.get('torch')}}` / `{{env.get('torch_npu')}}` |
| CANN | 9.1.0 |
| NPU | `{{env.get('npu_name')}}`，可见设备数 `{{env.get('npu_count')}}` |
| CPU 线程 | 4 |
| 精度 | BF16 autocast；参数存储/加载为 FP32 |
| 模式 | Eager，`fast=False`，`compile=False` |
| Transformer MHA Fast Path | 关闭 |
| 请求 | `example_request.json`，SHA-256 `{{manifest['request_sha256']}}` |
| NPU 计时 | 每轮前后 `torch.npu.synchronize()` |

模型加载与 formal 推理分开计时；每轮拆分 preprocess、纯 forward、postprocess 和未归属时间。Benchmark 与 Profiling 为独立进程。运行期间没有终止其他用户或系统进程。AscendBridge 对上游 Hugging Face 的默认 discovery 因外网连接超时，已使用同一 revision 的 `hf-mirror.com` API 保存实际 discovery 数据；dry-run/smoke 和最终规范检查均在本机完成。

## CPU/NPU Benchmark

所有延迟为 100 次 formal 样本统计，单位 ms；吞吐为成功请求数 / E2E 总时间。

| 指标 | CPU | NPU `npu:0` | CPU/NPU |
|---|---:|---:|---:|
| Model loading time | {f(cn['model_loading_time_ms'])} | {f(nn['model_loading_time_ms'])} | — |
| E2E mean | {f(cs['mean'])} | {f(ns['mean'])} | **{e2e:.3f}×** |
| E2E std | {f(cs['std'])} | {f(ns['std'])} | — |
| E2E P50 / P95 | {f(cs['p50'])} / {f(cs['p95'])} | {f(ns['p50'])} / {f(ns['p95'])} | — |
| E2E min / max | {f(cs['min'])} / {f(cs['max'])} | {f(ns['min'])} / {f(ns['max'])} | — |
| Forward mean | {f(cf['mean'])} | {f(nf['mean'])} | **{fwd:.3f}×** |
| Forward std | {f(cf['std'])} | {f(nf['std'])} | — |
| Forward P50 / P95 | {f(cf['p50'])} / {f(cf['p95'])} | {f(nf['p50'])} / {f(nf['p95'])} | — |
| Preprocess mean | {f(cn['preprocess_ms_stats']['mean'])} | {f(nn['preprocess_ms_stats']['mean'])} | — |
| Postprocess mean | {f(cn['postprocess_ms_stats']['mean'])} | {f(nn['postprocess_ms_stats']['mean'])} | — |
| Unattributed mean | {f(cn['unattributed_ms_stats']['mean'])} | {f(nn['unattributed_ms_stats']['mean'])} | — |
| Throughput (req/s) | {cn['throughput_requests_per_s']:.6f} | {nn['throughput_requests_per_s']:.6f} | **{tp:.3f}×** |
| Formal success | {cn['formal_completed']}/100 | {nn['formal_completed']}/100 | — |
| Outputs finite / stable | {cn['outputs_finite']} / {cn['outputs_identical']} | {nn['outputs_finite']} / {nn['outputs_identical']} | — |

### 正确性

| 请求 | CPU choice | NPU choice | 一致 | 最大 probability 差 |
|---:|---|---|---|---:|
'''+''.join(f"| {r['index']} | `{r['cpu_choice']}` | `{r['npu_choice']}` | {'是' if r['choice_match'] else '否'} | {r['max_probability_abs_diff']:.4f} |\n" for r in corr['requests'])+f'''\nCPU/NPU 输出 finite：`{corr['finite_cpu']}` / `{corr['finite_npu']}`。正式请求 choice 序列均为 `1`。输出 hash 已逐轮保存在 `cpu.json`、`npu.json`；跨设备 hash 不要求相同，因为 BF16 NPU/CPU 数值路径会产生小概率差异。

## 资源与负载证据

正式 NPU Benchmark 的 runtime HBM 快照：

| 时点 | 已用 MiB | 可用 MiB | 总 MiB |
|---|---:|---:|---:|
| Benchmark start | {m0.get('used_mib',float('nan')):.1f} | {m0.get('free_mib',float('nan')):.1f} | {m0.get('total_mib',float('nan')):.1f} |
| Benchmark end | {m1.get('used_mib',float('nan')):.1f} | {m1.get('free_mib',float('nan')):.1f} | {m1.get('total_mib',float('nan')):.1f} |

`npu-smi` 原文、进程和磁盘快照保存在 `resource_start.json`、`resource_end.json`、`resource_start.txt`、`resource_end.txt` 及 `npu.json`。Profiling 原始目录大小约 **{profile_size/1024/1024:.2f} MiB**；`environment.json` 记录了最终 16 个可见设备和整机资源。采集期间调度器在其他 NPU 上有进程运行，本轮没有终止它们，因此跨模型延迟只作事实参考。

## 独立 L1 Profiling

配置：CPU + NPU activities，L1，3 次手动 warmup + 1 次 active，`record_shapes=True`，`profile_memory=False`，active 请求前后同步。Profile 的 active wall time 为 **{meta.get('profiled_request_latency_ms',float('nan')):.3f} ms**，正式 Benchmark 使用独立计时，未把 `prof.step()` 或导出开销混入。

| Profiling 项目 | 真实值 |
|---|---:|
| Step Stage | {prof['step_summary']['total_time_ms']:.3f} ms |
| Computing | {prof['step_summary']['compute_time_ms']:.3f} ms |
| Preparing | {(manual.get('steps') or [{{}}])[0].get('preparing_us',float('nan'))/1000:.3f} ms |
| Communication | {prof['step_summary']['communication_time_ms']:.3f} ms |
| Kernel rows | {manual['kernel_rows']} |
| API calls | {manual['total_api_calls']} |
| Trace events | {trace['total_events']} |
| H2D / D2H | {trace['h2d_count']} / {trace['d2h_count']} |

Top device operators（CSV/AscendBridge）：
'''+''.join(f"- `{x['name']}`：{x['total_time_ms']:.4f} ms，{x['count']} 次\n" for x in ops)+'''\nTop kernel 聚合：
'''+''.join(f"- `{x['name']}`：{x['total_us']:.2f} μs，{x['count']} 次\n" for x in kernels)+f'''\nAPI 中 `launch` 次数为 {next((x['count'] for x in prof['api_summary']['top_by_total_time'] if x['name']=='launch'),0)}，累计 {next((x['total_time_ms'] for x in prof['api_summary']['top_by_total_time'] if x['name']=='launch'),0):.4f} ms；`aclrtLaunchKernelWithHostArgs` 也有大量调用，说明单次请求包含大量小 kernel，Host dispatch/launch 是主要开销来源之一。算子热点集中在 Cast、Transpose、MatMulV2、Mul、Add、LayerNormV3、SoftmaxV2。CSV task 统计含 AI vector/core、MIX 和少量 MEMCPY_ASYNC；通信时间为 0，H2D 为 {trace['h2d_count']}、D2H 为 {trace['d2h_count']}。\n\nTrace 分析结果为 `fallback_ops=[]`、`suspected_fallback_ops=[]`、`fallback_confidence=none`、`has_fallback=false`。CPU 侧 `linear`、`matmul`、`layernorm` 等是前端 dispatch/记录事件；当前 trace 没有把它们关联为已确认 fallback，不能据此证明所有输入形状均无 fallback。`analysis.db` 仅发现 `StepTraceTime` 表，算子时间以 CSV 和 trace 为准。\n\n## 历史模型对照\n\n| 模型 | 本轮/历史精度 | CPU E2E mean | NPU E2E mean | CPU/NPU | 统计口径 |
|---|---|---:|---:|---:|---|
| **SHARP-421M-3rounds-MLX（本轮）** | BF16 autocast | **{cs['mean']:.3f}** | **{ns['mean']:.3f}** | **{e2e:.3f}×** | 10 warmup + 100 formal |
| SHARP-421M-3rounds native | BF16 autocast | {hist_native['cpu']['e2e_ms_stats']['mean']:.3f} | {hist_native['npu']['e2e_ms_stats']['mean']:.3f} | {hist_native['speedup']['e2e_mean']:.3f}× | 10 + 100 |
| SHARP-421M-MLX（此前） | FP32 runtime | {hist_mlx['phase_metrics_ms']['cpu']['e2e_ms']['mean_ms']:.3f} | {hist_mlx['phase_metrics_ms']['npu']['e2e_ms']['mean_ms']:.3f} | {hist_mlx['speedup_cpu_over_npu']['e2e_mean']:.3f}× | 10 + 100 |
| SHARP-421M native 六轮 | FP32 | {hist_421['cpu']:.2f} | {hist_421['npu']:.2f} | {hist_421['speedup']:.2f}× | 历史报告 |

本轮 MLX 3-rounds 与 native 3-rounds 权重逐元素一致，配置和请求也保持同一组 3-rounds 语义；但两次运行时间、HBM/其他 NPU 负载和进程状态不同，因此只报告观测值，不把延迟差异归因于 MLX 格式或转换。此前 `sharp-421m-mlx` 使用 FP32 runtime，本轮使用 BF16 autocast，不能直接计算精度变化带来的性能结论。六轮 native 结果同样只作历史参考。CPU Fast Path、本轮 FP32 对照和任何优化路径均未执行。

## 复现命令与产物

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
PY=.venvs/sharp-laya-npu/bin/python
B=models/sharp-421m-3rounds-mlx/adaptation/benchmark
$PY models/sharp-421m-3rounds-mlx/adaptation/convert_mlx_checkpoint.py
$PY models/sharp-421m-3rounds-mlx/adaptation/validate_conversion.py --output models/sharp-421m-3rounds-mlx/adaptation/validation.json
$PY $B/benchmark.py --device cpu --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/cpu.json
$PY $B/benchmark.py --device npu:0 --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/npu.json
$PY $B/profile_npu.py --warmup 3 --output-dir $B/profiling
PROFILE=$(find $B/profiling/l1_profile -type d -name ASCEND_PROFILER_OUTPUT | head -1)
$PY /home/naie/.local/share/ascendbridge/repo/benchmark/scripts/benchmark_tool.py profiling "$PROFILE" --deep -j > $B/profiling_analysis.json
```

主要产物：`model_manifest.json`、`validation.json`、`conversion_manifest.json`、`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`、`cpu.json`、`npu.json`、逐次日志、`profiling/` 原始 CSV/SQLite/Trace、`profiling_analysis.json`、`trace_analysis.json`、`profiling_manual_summary.json`、`summary.json` 和本报告。\n\n本轮只做适配、正确性、性能基线和 Profiling；没有训练、量化、算子替换、图编译、融合或自动调优。
'''
# Fix accidental literal braces from f-string helper placeholders
report=report.replace('{{manifest[','{manifest[').replace("']}}", "']}")
report=report.replace('{{val[', '{val[').replace("']}}", "']}")
report=report.replace("{{env.get(", "{env.get(").replace("')}}", "')}")
report=report.replace("{{'通过，max diff=0' if not val['native_3rounds_mismatches'] else '不通过'}}", "{'通过，max diff=0' if not val['native_3rounds_mismatches'] else '不通过'}")
# Resolve escaped template expressions in the generated markdown.
repls={
 "{manifest['model_id']}":manifest['model_id'], "{manifest['revision']}":manifest['revision'],
 "{val['source_sha256']}":val['source_sha256'], "{val['converted_sha256']}":val['converted_sha256'],
 "{val['source_tensor_count']} / {val['parameter_elements']:,}":f"{val['source_tensor_count']} / {val['parameter_elements']:,}",
 "{', '.join(val['source_dtypes'])}":', '.join(val['source_dtypes']), "{val['loaded_parameter_dtype']}":val['loaded_parameter_dtype'],
 "{val['conversion_max_abs_diff']}":str(val['conversion_max_abs_diff']),
 "{'通过，max diff=0' if not val['native_3rounds_mismatches'] else '不通过'}":('通过，max diff=0' if not val['native_3rounds_mismatches'] else '不通过'),
 "{val['strict_load']}":val['strict_load'], "{env.get('executable')}":env.get('executable',''), "{env.get('torch')}":env.get('torch',''), "{env.get('torch_npu')}":env.get('torch_npu',''), "{env.get('npu_name')}":env.get('npu_name',''), "{env.get('npu_count')}":str(env.get('npu_count','')), "{manifest['request_sha256']}":manifest['request_sha256']}
for old,new in repls.items(): report=report.replace(old,new)
# write project report
(B/'benchmark_report.md').write_text(report,encoding='utf-8'); (PROJECT/'reports').mkdir(exist_ok=True); (PROJECT/'reports'/'sharp421m_3rounds_mlx_cpu_npu_benchmark_profiling_20261030.md').write_text(report,encoding='utf-8')
print('wrote',B/'summary.json',B/'benchmark_report.md')
print('speedups',e2e,fwd,tp,'profile MiB',profile_size/1024/1024)
