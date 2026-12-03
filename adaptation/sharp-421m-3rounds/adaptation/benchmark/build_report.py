#!/usr/bin/env python3
from pathlib import Path
import json, math, shutil, statistics, time
B=Path(__file__).resolve().parent; PACKAGE=B.parents[1]; PROJECT=PACKAGE.parent.parent
MODEL='ya9919/sharp-421m-3rounds'; REV='fa5e89a1de123ae8e064bdc836eecd6d7b631fc5'
def load(name): return json.loads((B/name).read_text())
def f(x,n=3): return '—' if x is None else f'{float(x):.{n}f}'
cpu=load('cpu.json'); npu=load('npu.json'); corr=load('correctness_comparison.json'); manifest=load('model_manifest.json'); validation=load('model_load_validation.json'); env=load('environment.json'); meta=load('profiling_metadata.json'); prof=load('profiling_analysis.json'); trace=load('trace_analysis.json'); tool=load('benchmark_tool_profiling.json'); temp=load('temperature_check.json')
cs=cpu['e2e_ms_stats']; ns=npu['e2e_ms_stats']; cfw=cpu['forward_ms_stats']; nfw=npu['forward_ms_stats']
e2e_speed=cs['mean']/ns['mean']; fw_speed=cfw['mean']/nfw['mean']; profile_size=sum(p.stat().st_size for p in (B/'profiling').rglob('*') if p.is_file())
step=(prof.get('step_trace',{}).get('rows_sample') or [{}])[0]
kd=prof.get('kernel_details') or {}; top=kd.get('top_by_total',[])[:10]
# Six-round baseline is the independently completed report for models/sharp-421m.
history={'model':'SHARP-421M（六轮）','cpu_e2e_mean_ms':9370.36,'npu_e2e_mean_ms':29.27,'cpu_fast_e2e_mean_ms':9417.44,'npu_speedup_reported':320.17,'source':'models/sharp-421m/reports/benchmark_20261027.md','precision':'FP32','warmup':10,'formal':100}
summary={
 'model':MODEL,'revision':REV,'model_identity':'FinL three-round comparator / native PyTorch','weights':validation,
 'protocol':{'precision':'BF16 autocast','mode':'Eager','compile':False,'fast':False,'mha_fastpath':False,'cpu_threads':4,'warmup':10,'formal':100,'npu':'npu:0','request_sha256':manifest['request_sha256']},
 'environment':{k:env.get(k) for k in ['timestamp_utc','python','executable','torch','torch_npu','npu_count','npu_name','platform']},
 'correctness':corr,
 'cpu':{k:cpu.get(k) for k in ['model_loading_time_ms','formal_completed','e2e_ms_stats','forward_ms_stats','preprocess_ms_stats','postprocess_ms_stats','unattributed_ms_stats','throughput_requests_per_s','forward_throughput_requests_per_s','outputs_finite','outputs_identical','choice_sequence']},
 'npu':{k:npu.get(k) for k in ['model_loading_time_ms','formal_completed','e2e_ms_stats','forward_ms_stats','preprocess_ms_stats','postprocess_ms_stats','unattributed_ms_stats','throughput_requests_per_s','forward_throughput_requests_per_s','outputs_finite','outputs_identical','choice_sequence','resource_end','npu_monitor']},
 'speedup':{'e2e_mean':e2e_speed,'forward_mean':fw_speed,'throughput':npu['throughput_requests_per_s']/cpu['throughput_requests_per_s']},
 'profiling':{'metadata':meta,'analysis':prof,'benchmark_tool':tool,'trace_analysis':trace,'profile_size_bytes':profile_size},
 'history_six_rounds':history,
 'environment_lock':{'uv_sync_attempt':'failed_due_to_no_space_while_resolving_new_torch_npu_cuda_dependencies','used_runtime':str(PROJECT/'.venvs/sharp-laya-npu/bin/python'),'uv_lock':str(Path('/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_3rounds/uv.lock'))},
}
(B/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
report=f'''# SHARP-421M-3rounds AscendBridge CPU/NPU Benchmark 与 L1 Profiling 报告

日期：2026-10-30 UTC  
目标模型：`{MODEL}`  
固定 revision：`{REV}`

## 结论

本轮完成 `ya9919/sharp-421m-3rounds` 的本地权重校验、AscendBridge discovery、dry-run、CPU/NPU smoke、正确性测试、CPU/NPU Benchmark 和独立 L1 Profiling。测试使用原生 PyTorch Laya Agent，没有训练、量化、算子替换、图编译、融合或自动调优，也没有修改原始权重。

CPU 和 NPU 均完成 10 次 warmup + 100 次 formal，100/100 成功；两端 formal 输出均 finite 且各自 100 次 hash 稳定。5 个正确性请求 choice 一致率为 **{corr['choice_match_count']}/{corr['request_count']}**，最大可观测 probability 绝对误差为 **{corr['max_probability_abs_diff']:.4f}**。没有模型级数值阈值，因此数值验收记录为“未判定”。

在本次固定输入和当前设备负载下，NPU E2E 平均延迟 **{ns['mean']:.3f} ms**，CPU E2E 平均延迟 **{cs['mean']:.3f} ms**，E2E 加速比 **{e2e_speed:.3f}×**；纯 forward 加速比 **{fw_speed:.3f}×**。

## 模型身份与权重验证

- Model Card 明确标识为 **FinL three-round comparator / native PyTorch**，训练描述为两阶段 SFT + native RLCD，未使用六轮 `sharp-421m` 替代。
- 权重 SHA-256：`{validation['sha256']}`；文件大小：`{manifest['files']['model.safetensors']['bytes']:,}` bytes。
- Safetensors：206 tensors，`{validation['parameter_elements']:,}` 参数元素；存储元素 dtype 为 `torch.float16`（另有 3 个 FP32 标量元素），全部 finite。
- Laya Agent 严格加载：missing keys=0，unexpected keys=0；加载后参数 dtype=`{validation['loaded_parameter_dtype']}`。
- 请求来自目标仓库自带 `example_request.json`，SHA-256：`{manifest['request_sha256']}`。

证据：`model_manifest.json`、`model_load_validation.json`、`README.md`、`Model_Card_EN.md`、`rl_agent_config.json`。

## 环境与测试方法

| 项目 | 实际值 |
|---|---|
| Python | `{env.get('python','').split()[0]}` |
| PyTorch | `{env.get('torch')}` |
| torch_npu | `{env.get('torch_npu')}` |
| CANN | 9.1.0 |
| NPU | `{env.get('npu_name')}`, 可见设备数 `{env.get('npu_count')}` |
| CPU 线程 | 4 |
| 推理 | Eager，`compile=False`，`fast=False` |
| 精度 | BF16 autocast |
| Transformer MHA Fast Path | 关闭 |
| NPU 计时 | 每次请求前后 `torch.npu.synchronize()` |

加载、预处理、纯 forward、后处理和未归属时间分别记录；模型加载时间不计入 formal 延迟。Profiling 使用独立进程，未混入 Benchmark 计时。

运行期间未终止其他用户或系统进程。Benchmark 结束后无本轮残留进程。正式 NPU 结束时 runtime HBM 使用约 **{npu.get('resource_end',{}).get('runtime_mem',{}).get('used_mib',float('nan')):.1f} MiB / {npu.get('resource_end',{}).get('runtime_mem',{}).get('total_mib',float('nan')):.1f} MiB**；磁盘快照显示工作区所在文件系统约 579T 可用。Profiling 原始目录约 **{profile_size/1024/1024:.1f} MiB**。

说明：按适配技能执行 `uv sync --extra ascend` 时，解析到新的 torch/torch_npu 依赖并因 `/home/naie` 缓存空间不足失败；随后清理了本轮失败隔离环境，Benchmark 使用提示词指定且已验证的 `.venvs/sharp-laya-npu`。`uv.lock` 已生成并保留，未影响正式测试。

## 正确性结果

| 请求 | CPU choice | NPU choice | 一致 | 最大 probability 绝对误差 |
|---:|---|---|---|---:|
'''+''.join(f"| {r['index']} | {r['cpu_choice']} | {r['npu_choice']} | {'是' if r['choice_match'] else '否'} | {r['max_probability_abs_diff']:.4f} |\n" for r in corr['requests'])+f'''\n全部 CPU/NPU 输出 finite：`{corr['finite_cpu']}` / `{corr['finite_npu']}`。正式测试输出序列均为 choice `1`。无完整 household 标签和模型级数值阈值，本报告不宣称任务精度验收通过。

## CPU/NPU Benchmark

| 指标 | CPU | NPU `npu:0` | CPU/NPU |
|---|---:|---:|---:|
| Model loading time (ms) | {f(cpu['model_loading_time_ms'])} | {f(npu['model_loading_time_ms'])} | — |
| E2E mean (ms) | {f(cs['mean'])} | {f(ns['mean'])} | **{e2e_speed:.3f}×** |
| E2E std (ms) | {f(cs['std'])} | {f(ns['std'])} | — |
| E2E P50 (ms) | {f(cs['p50'])} | {f(ns['p50'])} | — |
| E2E P95 (ms) | {f(cs['p95'])} | {f(ns['p95'])} | — |
| Forward mean (ms) | {f(cfw['mean'])} | {f(nfw['mean'])} | **{fw_speed:.3f}×** |
| Forward std (ms) | {f(cfw['std'])} | {f(nfw['std'])} | — |
| Forward P50/P95 (ms) | {f(cfw['p50'])} / {f(cfw['p95'])} | {f(nfw['p50'])} / {f(nfw['p95'])} | — |
| Preprocess mean (ms) | {f(cpu['preprocess_ms_stats']['mean'])} | {f(npu['preprocess_ms_stats']['mean'])} | — |
| Postprocess mean (ms) | {f(cpu['postprocess_ms_stats']['mean'])} | {f(npu['postprocess_ms_stats']['mean'])} | — |
| Unattributed mean (ms) | {f(cpu['unattributed_ms_stats']['mean'])} | {f(npu['unattributed_ms_stats']['mean'])} | — |
| Throughput (req/s) | {cpu['throughput_requests_per_s']:.6f} | {npu['throughput_requests_per_s']:.6f} | **{npu['throughput_requests_per_s']/cpu['throughput_requests_per_s']:.3f}×** |
| Formal success | {cpu['formal_completed']}/100 | {npu['formal_completed']}/100 | — |
| Formal outputs finite/stable | {cpu['outputs_finite']} / {cpu['outputs_identical']} | {npu['outputs_finite']} / {npu['outputs_identical']} | — |

吞吐按 100 次成功 formal 请求的 E2E 总时间计算。逐次数据保存在 `cpu.json`、`npu.json` 和 progress JSON。

## 独立 L1 Profiling

配置：CPU + NPU activities、L1、手动 warmup 3 次、active 1 次、`record_shapes=True`、`profile_memory=False`，请求前后同步。采集区间与 Benchmark 分开执行。

| 区间 | 时间 |
|---|---:|
| Profiling 进程加载 | {f(meta['model_loading_time_ms'])} ms |
| 3 次 warmup | {f(meta['warmup_total_ms'])} ms |
| 同步 active request | {f(meta['active_request_wall_ms'])} ms |
| `prof.step()` / export | {f(meta['profiler_step_ms'])} ms |
| Profiling session wall-clock | {f(meta['profiling_session_wall_ms'])} ms |

采集文件包括 `api_statistic.csv`、`kernel_details.csv`、`op_statistic.csv`、`operator_details.csv`、`step_trace_time.csv`、`task_time.csv`、`trace_view.json`、`analysis.db` 和 `ascend_pytorch_profiler_0.db`。Kernel 行数 **{kd.get('rows')}**，unique kernel names **{kd.get('unique_names')}**，kernel duration 合计 **{kd.get('total_duration_us'):.2f} μs**。Step Stage **{float(step.get('Stage',0)):.2f} μs**，Computing **{float(step.get('Computing',0)):.2f} μs**，Preparing **{float(step.get('Preparing',0)):.2f} μs**，Communication **{float(step.get('Communication',0)):.2f} μs**，Free **{float(step.get('Free',0)):.2f} μs**。

Top kernel（真实 CSV 汇总）：

'''+''.join(f"- `{x['name']}`：{x['total_us']:.2f} μs，{x['count']} 次\n" for x in top[:10])+f'''\nTrace 共 **{trace.get('total_events')}** events，NPU op 类型 {trace.get('npu_op_types')}，CPU op 类型 {trace.get('cpu_op_types')}；H2D **{trace.get('h2d_count')}**，D2H **{trace.get('d2h_count')}**。Trace 分析未发现已确认 fallback，`fallback_confidence=none`；这只说明本次采样没有足够关联证据，不能证明所有输入路径都没有 fallback。CPU 侧主要是调度和轻量操作，计算算子在 NPU 上执行。主要时间热点是 Cast、Cat/Transpose、Add、LayerNorm、Transpose copy、MatMul、Mul、Softmax 等。

AscendBridge 深度解析识别到 `analysis.db` 只有 `StepTraceTime` 表，未提供可用 operator 表；算子时间以 `kernel_details.csv` 和 Trace 为准。

## 与六轮 SHARP-421M 对照

| 模型 | 配置精度 | CPU E2E mean (ms) | NPU E2E mean (ms) | 报告内加速比 |
|---|---|---:|---:|---:|
| **SHARP-421M-3rounds（本轮）** | BF16 autocast | **{cs['mean']:.3f}** | **{ns['mean']:.3f}** | **{e2e_speed:.3f}×** |
| SHARP-421M（六轮） | FP32 | {history['cpu_e2e_mean_ms']:.2f} | {history['npu_e2e_mean_ms']:.2f} | {history['npu_speedup_reported']:.2f}× |

六轮数据来自 `models/sharp-421m/reports/benchmark_20261027.md`，其精度标注为 FP32；本轮为 BF16 autocast，且测试日期、HBM 背景、缓存状态和运行负载不同。因此这里只做事实性参考，不能把延迟差异归因于训练轮数，也不计算跨模型的严格性能比值。

## AscendBridge 阶段与复现命令

适配目录：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_3rounds/`。最终规范检查在写入 completed 状态前执行；`.status.json` 只在检查通过后生成。

```bash
cd {PROJECT}
source .venvs/sharp-laya-npu/bin/activate
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PYTHONPATH=$PWD/src/laya
PY=$PWD/.venvs/sharp-laya-npu/bin/python
AD=/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_3rounds
B=models/sharp-421m-3rounds/adaptation/benchmark
$PY $AD/demo.py --dry-run --device npu:0
$PY $AD/demo.py --smoke-test --device cpu
$PY $AD/demo.py --smoke-test --device npu:0
$PY $B/correctness.py --device cpu --output $B/correctness_cpu.json
$PY $B/correctness.py --device npu:0 --output $B/correctness_npu.json
$PY $B/benchmark.py --device cpu --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/cpu.json --progress $B/cpu_progress.json
$PY $B/benchmark.py --device npu:0 --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/npu.json --progress $B/npu_progress.json
$PY $B/profile_npu.py --output $B/profiling_metadata.json --profile-dir $B/profiling
$PY $B/profile_summary.py $B/profiling $B/profiling_analysis.json
```

## 产物与限制

- 模型与严格加载：`model_manifest.json`、`model_load_validation.json`、`ascendbridge_discovery.json`。
- 正确性：`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`、`temperature_check.json`。
- Benchmark：`cpu.json`、`npu.json`、`cpu_progress.json`、`npu_progress.json`、`summary.json`。
- Profiling：`profiling/`、`profiling_metadata.json`、`profiling_analysis.json`、`benchmark_tool_profiling.json`、`trace_analysis.json`。
- 资源：`environment.json`、`resource_start.txt`、`resource_end.txt`、运行日志。
- 本轮没有执行 CPU Fast Path、FP32 对照、图编译、量化、性能优化、训练或自动调优。
'''
(B/'benchmark_report.md').write_text(report)
# Also publish a project-level copy for convenient review.
reports=PROJECT/'reports'; reports.mkdir(exist_ok=True)
(reports/'sharp421m_3rounds_cpu_npu_benchmark_profiling_20261030.md').write_text(report)
print('wrote',B/'summary.json',B/'benchmark_report.md',reports/'sharp421m_3rounds_cpu_npu_benchmark_profiling_20261030.md')
