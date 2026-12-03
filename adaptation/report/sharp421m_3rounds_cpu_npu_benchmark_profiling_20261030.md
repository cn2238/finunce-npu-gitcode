# SHARP-421M-3rounds AscendBridge CPU/NPU Benchmark 与 L1 Profiling 报告

日期：2026-10-30 UTC  
目标模型：`ya9919/sharp-421m-3rounds`  
固定 revision：`fa5e89a1de123ae8e064bdc836eecd6d7b631fc5`

## 结论

本轮完成 `ya9919/sharp-421m-3rounds` 的本地权重校验、AscendBridge discovery、dry-run、CPU/NPU smoke、正确性测试、CPU/NPU Benchmark 和独立 L1 Profiling。测试使用原生 PyTorch Laya Agent，没有训练、量化、算子替换、图编译、融合或自动调优，也没有修改原始权重。

CPU 和 NPU 均完成 10 次 warmup + 100 次 formal，100/100 成功；两端 formal 输出均 finite 且各自 100 次 hash 稳定。5 个正确性请求 choice 一致率为 **5/5**，最大可观测 probability 绝对误差为 **0.0044**。没有模型级数值阈值，因此数值验收记录为“未判定”。

在本次固定输入和当前设备负载下，NPU E2E 平均延迟 **39.959 ms**，CPU E2E 平均延迟 **10565.388 ms**，E2E 加速比 **264.408×**；纯 forward 加速比 **274.610×**。

## 模型身份与权重验证

- Model Card 明确标识为 **FinL three-round comparator / native PyTorch**，训练描述为两阶段 SFT + native RLCD，未使用六轮 `sharp-421m` 替代。
- 权重 SHA-256：`891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c`；文件大小：`842,609,210` bytes。
- Safetensors：206 tensors，`421,293,830` 参数元素；存储元素 dtype 为 `torch.float16`（另有 3 个 FP32 标量元素），全部 finite。
- Laya Agent 严格加载：missing keys=0，unexpected keys=0；加载后参数 dtype=`torch.float32`。
- 请求来自目标仓库自带 `example_request.json`，SHA-256：`3bb1451ad33e4039fb907c9bd6f0d6be21b46c4f2ef20669771f1367c127a42f`。

证据：`model_manifest.json`、`model_load_validation.json`、`README.md`、`Model_Card_EN.md`、`rl_agent_config.json`。

## 环境与测试方法

| 项目 | 实际值 |
|---|---|
| Python | `3.12.13` |
| PyTorch | `2.12.0+cpu` |
| torch_npu | `2.12.0` |
| CANN | 9.1.0 |
| NPU | `Ascend910_9382`, 可见设备数 `16` |
| CPU 线程 | 4 |
| 推理 | Eager，`compile=False`，`fast=False` |
| 精度 | BF16 autocast |
| Transformer MHA Fast Path | 关闭 |
| NPU 计时 | 每次请求前后 `torch.npu.synchronize()` |

加载、预处理、纯 forward、后处理和未归属时间分别记录；模型加载时间不计入 formal 延迟。Profiling 使用独立进程，未混入 Benchmark 计时。

运行期间未终止其他用户或系统进程。Benchmark 结束后无本轮残留进程。正式 NPU 结束时 runtime HBM 使用约 **60161.8 MiB / 62740.0 MiB**；磁盘快照显示工作区所在文件系统约 579T 可用。Profiling 原始目录约 **15.5 MiB**。

说明：按适配技能执行 `uv sync --extra ascend` 时，解析到新的 torch/torch_npu 依赖并因 `/home/naie` 缓存空间不足失败；随后清理了本轮失败隔离环境，Benchmark 使用提示词指定且已验证的 `.venvs/sharp-laya-npu`。`uv.lock` 已生成并保留，未影响正式测试。

## 正确性结果

| 请求 | CPU choice | NPU choice | 一致 | 最大 probability 绝对误差 |
|---:|---|---|---|---:|
| 0 | 1 | 1 | 是 | 0.0044 |
| 1 | C | C | 是 | 0.0034 |
| 2 | 1 | 1 | 是 | 0.0022 |
| 3 | 1 | 1 | 是 | 0.0004 |
| 4 | 1 | 1 | 是 | 0.0033 |

全部 CPU/NPU 输出 finite：`True` / `True`。正式测试输出序列均为 choice `1`。无完整 household 标签和模型级数值阈值，本报告不宣称任务精度验收通过。

## CPU/NPU Benchmark

| 指标 | CPU | NPU `npu:0` | CPU/NPU |
|---|---:|---:|---:|
| Model loading time (ms) | 15614.126 | 14241.049 | — |
| E2E mean (ms) | 10565.388 | 39.959 | **264.408×** |
| E2E std (ms) | 404.774 | 7.414 | — |
| E2E P50 (ms) | 10690.677 | 41.413 | — |
| E2E P95 (ms) | 11082.417 | 49.235 | — |
| Forward mean (ms) | 10545.649 | 38.402 | **274.610×** |
| Forward std (ms) | 404.696 | 7.136 | — |
| Forward P50/P95 (ms) | 10664.679 / 11063.491 | 39.855 / 47.325 | — |
| Preprocess mean (ms) | 3.173 | 0.943 | — |
| Postprocess mean (ms) | 0.766 | 0.126 | — |
| Unattributed mean (ms) | 15.800 | 0.487 | — |
| Throughput (req/s) | 0.094649 | 25.025879 | **264.408×** |
| Formal success | 100/100 | 100/100 | — |
| Formal outputs finite/stable | True / True | True / True | — |

吞吐按 100 次成功 formal 请求的 E2E 总时间计算。逐次数据保存在 `cpu.json`、`npu.json` 和 progress JSON。

## 独立 L1 Profiling

配置：CPU + NPU activities、L1、手动 warmup 3 次、active 1 次、`record_shapes=True`、`profile_memory=False`，请求前后同步。采集区间与 Benchmark 分开执行。

| 区间 | 时间 |
|---|---:|
| Profiling 进程加载 | 7092.286 ms |
| 3 次 warmup | 535.374 ms |
| 同步 active request | 85.318 ms |
| `prof.step()` / export | 5762.817 ms |
| Profiling session wall-clock | 5960.110 ms |

采集文件包括 `api_statistic.csv`、`kernel_details.csv`、`op_statistic.csv`、`operator_details.csv`、`step_trace_time.csv`、`task_time.csv`、`trace_view.json`、`analysis.db` 和 `ascend_pytorch_profiler_0.db`。Kernel 行数 **2175**，unique kernel names **61**，kernel duration 合计 **19196.76 μs**。Step Stage **82784.50 μs**，Computing **19196.76 μs**，Preparing **3260.50 μs**，Communication **0.00 μs**，Free **63587.76 μs**。

Top kernel（真实 CSV 汇总）：

- `aclnnInplaceCopy_CastAiCore_Cast`：3722.72 μs，468 次
- `aclnnCat_TransposeAiCore_Transpose`：1682.22 μs，112 次
- `aclnnAdd_AddAiCore_Add`：1215.30 μs，145 次
- `aclnnLayerNormWithImplMode_LayerNormV3WithImplMode_LayerNormV3`：1095.82 μs，62 次
- `aclnnInplaceCopy_TransposeAiCore_Transpose`：1090.16 μs，58 次
- `aclnnMatmul_MatMulCommon_MatMulV2`：1050.78 μs，112 次
- `aclnnMul_MulAiCore_Mul`：1040.06 μs，141 次
- `aclnnNeg_TransposeAiCore_Transpose`：952.30 μs，56 次
- `aclnnSoftmax_SoftmaxAiCore_SoftmaxV2`：839.34 μs，30 次
- `aclnnSWhere_SelectV2AiCore_SelectV2`：588.08 μs，28 次

Trace 共 **38525** events，NPU op 类型 101，CPU op 类型 79；H2D **3**，D2H **0**。Trace 分析未发现已确认 fallback，`fallback_confidence=none`；这只说明本次采样没有足够关联证据，不能证明所有输入路径都没有 fallback。CPU 侧主要是调度和轻量操作，计算算子在 NPU 上执行。主要时间热点是 Cast、Cat/Transpose、Add、LayerNorm、Transpose copy、MatMul、Mul、Softmax 等。

AscendBridge 深度解析识别到 `analysis.db` 只有 `StepTraceTime` 表，未提供可用 operator 表；算子时间以 `kernel_details.csv` 和 Trace 为准。

## 与六轮 SHARP-421M 对照

| 模型 | 配置精度 | CPU E2E mean (ms) | NPU E2E mean (ms) | 报告内加速比 |
|---|---|---:|---:|---:|
| **SHARP-421M-3rounds（本轮）** | BF16 autocast | **10565.388** | **39.959** | **264.408×** |
| SHARP-421M（六轮） | FP32 | 9370.36 | 29.27 | 320.17× |

六轮数据来自 `models/sharp-421m/reports/benchmark_20261027.md`，其精度标注为 FP32；本轮为 BF16 autocast，且测试日期、HBM 背景、缓存状态和运行负载不同。因此这里只做事实性参考，不能把延迟差异归因于训练轮数，也不计算跨模型的严格性能比值。

## AscendBridge 阶段与复现命令

适配目录：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_3rounds/`。最终规范检查在写入 completed 状态前执行；`.status.json` 只在检查通过后生成。

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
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
