# SHARP-421M-MLX CPU / Ascend NPU Benchmark 与 Profiling 报告

测试日期：2026-10-27 UTC  
模型：`SHARP-421M-MLX`  
模型目录：`models/sharp-421m-mlx`  
报告目录：`models/sharp-421m-mlx/adaptation/benchmark/`

## 结论

在固定的 `example_request.json`、FP32 Eager、单请求、10 次 warmup + 100 次正式测试条件下，转换后的 MLX checkpoint 在 CPU 上 E2E 平均延迟为 **9639.04 ms**，在 `npu:0` 上为 **27.79 ms**，CPU 平均 E2E 延迟 / NPU 平均 E2E 延迟为 **346.81x**。纯前向平均延迟分别为 9635.25 ms 和 26.67 ms，加速比为 **361.31x**。NPU E2E 吞吐为 **35.9801 req/s**。

CPU 与 NPU 的 100 次正式输出均为有限值且各自完全一致；CPU choice 为 `3`，NPU choice 为 `3`，三项概率的最大绝对差为 `0.0001`。NPU L1 Profile 未发现已确认的 CPU fallback，但 AscendBridge 给出的 fallback 置信度为 `none`，因此该结果表示“当前 trace 没有 fallback 证据”，不等价于对所有可能输入形状的证明。

## 环境与权重来源

| 项目 | 实际值 |
|---|---|
| Python | 3.12.13 |
| PyTorch | 2.12.0+cpu |
| torch_npu | 2.12.0 |
| Transformers | 4.57.6 |
| Laya | 0.4.2 |
| CANN | 9.1.0 (`/usr/local/Ascend/cann-9.1.0`) |
| npu-smi | 25.5.2 |
| NPU | `npu:0`，Ascend910 |
| 权重来源 | MLX FP16 checkpoint，206 tensors |
| 转换后运行时 | Laya checkpoint，参数 `torch.float32` |
| 原始权重 SHA-256 | `2f4f14cfa676fee5c10ddd5207df8b97de3e2dfb1789d61c9c204e68d35bf027` |
| 转换 checkpoint SHA-256 | `ff641b4ee145f8b31b26dd7e7ef9fcc86b71e3ed9a37840847747876783133e4` |

转换只做参数键名映射；未转置、量化或改写原始权重。Benchmark 使用 `adaptation/converted_checkpoint/`，没有用原生 SHARP-421M 权重替代 MLX 权重，也没有重新下载模型或执行 `uv sync`。

## 测试方法

- CPU 和 NPU 在独立进程中各加载一个 Laya `Agent`；模型加载计时与请求计时分开。
- 请求文件为 `models/sharp-421m-mlx/example_request.json`，CPU/NPU 输入完全相同。
- 推理配置为 FP32 runtime、PyTorch Eager、`fast=False`、`compile=False`。
- `torch.backends.mha.set_fastpath_enabled(False)`；CPU 本轮也按同一关闭配置执行。未额外运行 CPU 原生 Fast Path，因此不把不同执行路径混入本表。
- CPU 固定 4 个 PyTorch 线程。
- 每个设备先 warmup 10 次，再正式重复 100 次；warmup 不进入统计。
- 每轮拆分为 preprocessing、同步后的纯 forward、postprocessing 和 E2E。NPU forward 前后及请求边界均调用 `torch.npu.synchronize()`。
- 每轮检查结构化输出、logits 和 action tensor 的 NaN/Inf；保存每轮原始 phase 样本。
- 正式 Benchmark 与独立 Profiling 使用不同进程和不同计时数据。

### 延迟与吞吐

所有延迟单位为 ms；均值、标准差、P50、P95、最小值和最大值均来自 100 次正式样本。吞吐为 `1000 / E2E mean`。

| 设备 | Model Loading | 阶段 | Mean | Std | P50 | P95 | Min | Max | Throughput |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 26344.85 | preprocess | 2.79 | 1.41 | 2.23 | 6.69 | 1.82 | 7.96 | — |
| CPU | 26344.85 | forward | 9635.25 | 443.79 | 9505.08 | 10578.44 | 9048.08 | 11364.93 | — |
| CPU | 26344.85 | postprocess | 0.99 | 0.71 | 0.68 | 2.66 | 0.49 | 3.59 | — |
| CPU | 26344.85 | **E2E** | **9639.04** | **443.85** | **9507.98** | **10585.68** | **9051.07** | **11367.77** | **0.1037 req/s** |
| Ascend `npu:0` | 3118.95 | preprocess | 0.75 | 0.04 | 0.77 | 0.79 | 0.71 | 1.00 | — |
| Ascend `npu:0` | 3118.95 | forward | 26.67 | 0.58 | 26.88 | 27.25 | 25.78 | 28.41 | — |
| Ascend `npu:0` | 3118.95 | postprocess | 0.30 | 0.03 | 0.30 | 0.32 | 0.27 | 0.55 | — |
| Ascend `npu:0` | 3118.95 | **E2E** | **27.79** | **0.62** | **28.02** | **28.41** | **26.84** | **29.56** | **35.9801 req/s** |

### 加速比

| 指标 | CPU Mean | NPU Mean | CPU / NPU |
|---|---:|---:|---:|
| E2E | 9639.04 ms | 27.79 ms | **346.81x** |
| 纯 forward | 9635.25 ms | 26.67 ms | **361.31x** |
| preprocess | 2.79 ms | 0.75 ms | 3.70x |
| postprocess | 0.99 ms | 0.30 ms | 3.30x |

模型加载时间没有计入上述吞吐和延迟；它受首次导入、权重读取、设备初始化及当前文件系统状态影响，不能与正式单轮推理直接相加作服务吞吐估计。

## 正确性与输出检查

| 检查项 | CPU | NPU |
|---|---:|---:|
| 100 次结果 finite | true | true |
| 100 次 logits finite | true | true |
| 100 次 action finite | true | true |
| 100 次结构化输出完全一致 | true | true |
| choice | `3` | `3` |

概率输出如下（JSON 中保留的四位小数）：

| 选项 | CPU | NPU | 绝对差 |
|---|---:|---:|---:|
| 1 | 0.2513 | 0.2512 | 0.0001 |
| 2 | 0.3389 | 0.3389 | 0.0000 |
| 3 | 0.4097 | 0.4098 | 0.0001 |

完整结果和每轮检查保存在 `cpu.json`、`npu.json`；两侧运行时参数 dtype 均为 `torch.float32`，参数设备分别为 `cpu` 和 `npu:0`。

## NPU 资源、进程与磁盘

Benchmark 原始 JSON 的 `torch.npu.mem_get_info()` 快照显示：

| 时点 | 总 HBM | 已用 HBM | 可用 HBM |
|---|---:|---:|---:|
| Benchmark 前 | 62740 MiB | 57469.66 MiB | 5270.34 MiB |
| Benchmark 后 | 62740 MiB | 59376.18 MiB | 3363.82 MiB |

机器 16 个 Chip 的 HBM 常驻占用确实较高，会减少可用余量并可能影响更长输入、批量或并发测试；本轮固定请求没有 OOM。Benchmark 前后 `npu-smi` 及 Profiling 前后原始全文均保存在 JSON 中。正式测试很短，后台 monitor 只采到 1 个样本，因此 HBM 变化主要以前后快照为准。

最终资源检查时 8 个 NPU 均为 `Health=OK`，`npu-smi` 显示 8 个 NPU 均无运行进程；Profiling 目录约 14 MiB，项目所在文件系统仍有约 586 TiB 可用。最终检查原文见 `final_resource_check.txt`。本次没有终止其他用户进程。

## 独立 Ascend Profiling

Profiling 在正式 Benchmark 之后以独立进程执行：NPU Agent 加载后 warmup 10 次，使用 `torch_npu.profiler` CPU+NPU activity、L1、`PipeUtilization`、`record_shapes=True`、不采集 L2 和 memory profile，只采集 1 个 warmed request。原始目录为：

`profiling/l1_profile/*/ASCEND_PROFILER_OUTPUT/`

AscendBridge 解析结果为 `profiling_analysis.json` 和 `trace_analysis.json`；对 `kernel_details.csv`、`task_time.csv`、trace 事件的二次聚合为 `profiling_manual_summary.json`。

### Step、API 和算子证据

| 项目 | 结果 |
|---|---:|
| Profile step 数 | 1 |
| Step 总时间 | 39.2625 ms |
| Computing | 15.3670 ms |
| Preparing | 3.3013 ms |
| Free | 23.8957 ms |
| Communication | 0 ms |
| API 调用总数 | 5698 |
| Kernel rows / launches | 1667 |
| AscendBridge operator rows | 37 |

AscendBridge 按算子累计设备时间的前项：

| 算子 | 次数 | 总时间 |
|---|---:|---:|
| Transpose | 235 | 3.7491 ms |
| MatMulV2 | 128 | 2.8792 ms |
| Mul | 281 | 1.6359 ms |
| Add | 145 | 1.0355 ms |
| LayerNormV3 | 62 | 0.9751 ms |
| SoftmaxV2 | 30 | 0.7121 ms |
| Slice | 168 | 0.6519 ms |
| SelectV2 | 28 | 0.6160 ms |
| AsStrided | 84 | 0.5596 ms |
| ReduceAll | 28 | 0.4051 ms |

按 `kernel_details.csv` 的 kernel 名称聚合后，前项为：

| Kernel | 次数 | 总时间 | 平均 |
|---|---:|---:|---:|
| `aclnnMatmul_MatMulCommon_MatMulV2` | 112 | 2.5495 ms | 22.763 us |
| `aclnnCat_TransposeAiCore_Transpose` | 112 | 1.6480 ms | 14.714 us |
| `aclnnAdd_AddAiCore_Add` | 145 | 1.0355 ms | 7.141 us |
| `aclnnLayerNormWithImplMode_LayerNormV3WithImplMode_LayerNormV3` | 62 | 0.9751 ms | 15.728 us |
| `aclnnNeg_TransposeAiCore_Transpose` | 56 | 0.9366 ms | 16.726 us |
| `aclnnMul_MulAiCore_Mul` | 141 | 0.8776 ms | 6.224 us |
| `aclnnSoftmax_SoftmaxAiCore_SoftmaxV2` | 30 | 0.7121 ms | 23.735 us |

`task_time.csv` 中有 1449 个 AI vector core task（累计 11.6367 ms）、184 个 AI core task（3.2496 ms）、32 个 MIX_AIV task（0.4178 ms），另有 4 个 `MEMCPY_ASYNC` task（4.72 us）。

### Host/Device、数据搬运和 fallback

- API 统计中 `launch` 为 1667 次、累计 9.9538 ms；`aclrtLaunchKernelWithHostArgs` 为 1667 次、累计 8.5282 ms。这说明单次请求由大量小 kernel 组成，Host dispatch/launch 开销在 profile 中占有明显比例。
- `aclnnCat`（85 次，1.8694 ms）、`aclnnMatmul`（196 次，1.8256 ms）、`aclnnMul`（141 次，1.5955 ms）是较大的 host API 累计项。API 与 kernel/step 时间存在嵌套和不同统计边界，不能直接相加。
- AscendBridge trace 共 28610 个事件，其中 CPU op 4161 个、NPU op 2821 个；`dispatch_on_cpu` 中有 `linear` 和 `scaled_dot_product_attention`，但当前 trace 没有把它们判为 fallback。它们是前端 dispatch 事件，不能单凭名称认定 CPU 执行。
- 工具解析得到 H2D=3、D2H=0，`fallback_ops=[]`、`suspected_fallback_ops=[]`、`has_fallback=false`、`fallback_confidence=none`。原始 trace 含 `HostToDevice` / `MEMCPY_ASYNC` 标记；不同解析层的事件数因事件粒度不同，不应互相当作同一计数。
- `analysis.db` 仅有 `StepTraceTime` 表，没有 operator 表；算子和 kernel 结论因此来自 CSV 与 trace，而不是伪造的 SQLite 算子表。

### Profiling 与正式 Benchmark 的边界

正式 Benchmark 的 NPU forward/E2E 均为 26.67/27.79 ms；Profile 中单步为 39.26 ms，Profiler 记录的请求 wall latency 为 41.53 ms，profile wall time 为 5854.46 ms。Profile 会引入事件采集、同步和解析边界开销，且 profile step 只覆盖其采集窗口，因此不能拿 39.26 ms 替换 27.79 ms 的正式结果。

## 与 SHARP-421M、SHARP-322M 的比较

此前报告也采用 FP32 Eager、10 次 warmup + 100 次正式重复、单固定请求和 NPU 同步计时；但模型权重、Encoder/Tokenizer、输入内容和运行时资源快照需要分别记录，不能把差异全部归因于参数量。

| 模型 / 变体 | CPU Slow Mean | CPU Fast Mean | NPU Mean | CPU Slow / NPU |
|---|---:|---:|---:|---:|
| SHARP-421M-MLX（本次） | 9639.04 ms | — | 27.79 ms | **346.81x** |
| SHARP-421M native（此前） | 9370.36 ms | 9417.44 ms | 29.27 ms | 320.17x |
| SHARP-322M native（此前） | 7645.03 ms | 7759.84 ms | 23.19 ms | 329.62x |

SHARP-421M-MLX 与 native SHARP-421M 使用同类 421M 请求配置，可作为同口径部署基线：本次 MLX 转换版 NPU E2E 均值比此前 29.27 ms 低约 4.0%，CPU Slow 均值比此前 9370.36 ms 高约 2.9%；这只是两次运行的观测差异，不能在没有重复实验和完全相同系统负载时解释为转换本身的收益或损失。SHARP-322M 的原始请求结构与模型规模不同，本报告只并列原始均值和各自 CPU/NPU 比值，不计算跨模型的参数归因比值。

CPU Fast Path 结果仅在此前 native SHARP-421M/322M 报告中作为补充：分别为 9417.44 ms 和 7759.84 ms，均未优于对应 Slow Path；本次 MLX benchmark 严格保持 `fast=False`、MHA Fast Path 关闭，没有增加另一执行路径。

## 产物与可复现命令

主要产物：

- `benchmark.py`：CPU/NPU 正式 Benchmark 脚本。
- `cpu.json`、`npu.json`：逐轮原始样本、统计、输出、资源快照。
- `profile_npu.py`：独立 NPU L1 Profiling 脚本。
- `profiling/`：原始 Ascend Profiler 结果和 `profile_metadata.json`。
- `profiling_analysis.json`、`trace_analysis.json`：AscendBridge 解析结果。
- `profile_summary.py`、`profiling_manual_summary.json`：CSV/trace 二次聚合脚本和结果。
- `summary.json`：机器可读的综合汇总。
- `final_resource_check.txt`：最终设备、进程和磁盘检查。

在项目目录执行（不下载模型、不安装依赖）：

```bash
cd /home/naie/work/slai/user-fenfenhzong/finance_npu
PY=.venvs/sharp-laya-npu/bin/python
OUT=models/sharp-421m-mlx/adaptation/benchmark

$PY "$OUT/benchmark.py" --device cpu --warmup 10 --repeats 100 \
  --cpu-threads 4 --output "$OUT/cpu.json"
$PY "$OUT/benchmark.py" --device npu:0 --warmup 10 --repeats 100 \
  --cpu-threads 4 --output "$OUT/npu.json"

$PY "$OUT/profile_npu.py" --warmup 10 --output-dir "$OUT/profiling"
PROFILE=$(find "$OUT/profiling/l1_profile" -type d -name ASCEND_PROFILER_OUTPUT | head -1)
.venvs/sharp-laya-npu/bin/python \
  /home/naie/.local/share/ascendbridge/repo/benchmark/scripts/benchmark_tool.py \
  profiling "$PROFILE" --deep -j > "$OUT/profiling_analysis.json"
TRACE=$(find "$OUT/profiling/l1_profile" -type f -name trace_view.json | head -1)
.venvs/sharp-laya-npu/bin/python \
  /home/naie/.local/share/ascendbridge/repo/benchmark/scripts/benchmark_tool.py \
  trace "$TRACE" -j > "$OUT/trace_analysis.json"
$PY "$OUT/profile_summary.py" "$PROFILE" \
  --output "$OUT/profiling_manual_summary.json"
```

本轮只做测试和瓶颈定位，没有修改模型权重、算子或执行路径，也没有执行性能优化。
