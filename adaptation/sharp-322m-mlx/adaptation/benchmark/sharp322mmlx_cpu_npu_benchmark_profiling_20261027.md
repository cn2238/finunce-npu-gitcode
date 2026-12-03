# SHARP-322M-MLX Ascend NPU 部署、正确性、Benchmark 与 Profiling 报告

- 测试日期：2026-10-27 UTC
- 模型：`ya9919/sharp-322m-mlx`（SHARP-322M-MLX）
- 项目：`/home/naie/work/slai/user-fenfenhzong/finance_npu`
- 模型目录：`models/sharp-322m-mlx/`
- 报告与产物目录：`models/sharp-322m-mlx/adaptation/benchmark/`

## 结论

SHARP-322M-MLX 已成功部署到 Ascend `npu:0`。转换后的 checkpoint 被 Laya Agent 正确加载，参数设备为 `npu:0`，运行参数 dtype 为 `torch.float32`；AscendBridge dry-run、adaptation check 和 NPU smoke-test 均通过。

在固定 `example_request.json`、FP32 Eager、`fast=False`、`compile=False`、MHA Fast Path 关闭、4 个 CPU 线程、10 次 warmup、100 次正式请求的口径下，CPU E2E 平均延迟为 **7993.20 ms**，NPU 为 **23.71 ms**，NPU 相对 CPU 的 E2E 加速比为 **337.18×**，吞吐分别为 **0.1251 req/s** 和 **42.1829 req/s**。CPU/NPU 100 次正式输出均稳定且 finite，choice 均为 `A`。

当前没有发现功能性未解决问题。设备存在持续的高 HBM 常驻占用：Benchmark 前 `npu:0` runtime 可用 HBM 5269.38 MiB，加载模型及测试后可用 3877.97 MiB；本轮无 OOM。该资源状态会限制更长输入、批量或并发测试的余量，但没有阻止本轮固定请求基线。

## 环境与模型适配

| 项目 | 实际值 |
|---|---|
| Python | 3.12.13 |
| PyTorch | 2.12.0+cpu |
| torch_npu | 2.12.0 |
| Transformers | 4.57.6 |
| Laya | 复用项目 `src/laya` |
| CANN | 9.1.0 |
| npu-smi | 25.5.2 |
| 设备 | Ascend910，目标 `npu:0` |
| 模型结构 | mmBERT/ModernBERT-base，22 层，hidden size 768，12 heads |
| 权重张量 | 170 个，321,908,998 个元素 |
| 原始存储 | MLX checkpoint，FP16 |
| 运行计算 | Agent 加载后 FP32 |
| 推理模式 | PyTorch Eager，`fast=False`，`compile=False` |
| MHA Fast Path | 关闭 |
| CPU 线程 | 4 |

MLX checkpoint 从 Hugging Face 镜像下载到新目录，未覆盖原始模型文件。转换脚本只重映射容器键名：`act_head.layers.*`、`scorer.layers.*` 和 PyTorch MHA `in_proj` 名称；未转置、量化、cast 或修改数值。逐张量验证结果为 170/170 形状匹配、dtype 匹配、元素级数值差为 0。

| 文件 | SHA-256 |
|---|---|
| 原始 MLX `model.safetensors` | `235133fdc72ebc952f54fe223e6a574da324cce15132f14d435b6b8368399260` |
| 转换 checkpoint | `debc8cf9a8743fbfe82e724528cd2df1c3478a02b97ee9126af2d578a29aa06d` |
| 原生 SHARP-322M 参考权重 | `71961318b75c108cf03e243a7d24df28f938e36d1e4f042ea124c357ef52ba53` |

AscendBridge 独立 adaptation 位于 `/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_322m_mlx`，其 `models` 链接指向本报告使用的转换 checkpoint；`check_adaptation.py --adapt sharp_322m_mlx --skip-status` 和带 `.status.json` 的完整检查均通过。

## 测试方法

CPU 与 NPU 使用独立进程，各自只加载一个 Agent。请求来自 `models/sharp-322m-mlx/example_request.json`。每次请求分别记录 preprocessing、同步 forward、postprocessing 和 E2E；NPU forward 前后均调用 `torch.npu.synchronize()`。模型加载计时从 Agent 创建前开始，和推理时间分开。正式测试前完成 10 次 warmup，正式测试 100 次；warmup 不计入统计。Benchmark 与 Profiling 是不同进程，Profiling 的时间不进入下表。

每次正式请求检查结果、logits、action 是否 finite，并检查 100 次结构化输出是否完全一致。所有结论只针对该固定请求和本次设备资源状态，不代表独立题目准确率。

## CPU/NPU 性能结果

### E2E 延迟与吞吐

| 配置 | Model Loading (ms) | Mean (ms) | Std (ms) | P50 (ms) | P95 (ms) | Min (ms) | Max (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU，MHA Fast Path 关闭 | 3917.14 | 7993.20 | 416.18 | 7901.92 | 8802.77 | 7417.65 | 9844.22 | 0.1251 |
| Ascend NPU `npu:0`，MHA Fast Path 关闭 | 16341.95 | 23.71 | 2.94 | 22.32 | 28.83 | 21.91 | 38.29 | 42.1829 |

加速比按正式请求平均延迟计算：

- E2E：`7993.1959 / 23.7063 = 337.18×`
- 纯 forward：`7989.9615 / 22.5506 = 354.31×`
- preprocessing：`2.5086 / 0.7521 = 3.34×`
- postprocessing：`0.7170 / 0.3335 = 2.15×`

### 分阶段统计

| 阶段 | CPU Mean / Std / P50 / P95 (ms) | NPU Mean / Std / P50 / P95 (ms) |
|---|---:|---:|
| Preprocessing | 2.5086 / 0.9873 / 2.1876 / 4.5538 | 0.7521 / 0.2011 / 0.7040 / 0.8378 |
| Forward（同步） | 7989.9615 / 416.1607 / 7896.3466 / 8799.6823 | 22.5506 / 2.7352 / 21.2892 / 27.6126 |
| Postprocessing | 0.7170 / 0.3730 / 0.5841 / 1.6500 | 0.3335 / 0.2046 / 0.2918 / 0.3815 |
| E2E | 7993.1959 / 416.1828 / 7901.9243 / 8802.7683 | 23.7063 / 2.9439 / 22.3200 / 28.8269 |

### 正确性

| 项目 | CPU | NPU |
|---|---|---|
| 参数设备 | `cpu` | `npu:0` |
| 参数 dtype | `torch.float32` | `torch.float32` |
| choice | `A` | `A` |
| 概率 | A=0.3880，B=0.2893，C=0.3227 | A=0.3880，B=0.2892，C=0.3228 |
| confidence | 0.0068 | 0.0068 |
| answer_confidence | 0.3880 | 0.3880 |
| 100 次结果 | 完全一致 | 完全一致 |
| finite 检查 | result/logits/action 均通过 | result/logits/action 均通过 |

CPU/NPU 概率最大绝对差为 `0.0001`，choice、confidence 和 answer confidence 一致。与原生 SHARP-322M 的 CPU/NPU 结果对照时，choice、概率、confidence 和 answer confidence 均完全相同；转换权重与原生权重逐元素一致。

## NPU Profiling 证据

Profiling 使用独立的 `torch_npu.profiler` L1 采集，活动为 CPU+NPU，`PipeUtilization`、`record_shapes=True`，单个已经 warmup 的请求。原始目录约 13 MiB，未使用正式 Benchmark 计时。

| 项目 | 实际值 |
|---|---:|
| Profiled request wall time | 34.3402 ms |
| Profiler step stage | 32.4345 ms |
| Computing | 10.6405 ms |
| Preparing | 3.9330 ms |
| Free | 21.7939 ms |
| Communication | 0 ms |
| Kernel rows | 1331 |
| API rows | 54 |
| API calls（Count 汇总） | 4564 |
| Trace events | 22958 |
| H2D events | 2680 |
| D2H events | 0 |
| CPU fallback | 未发现 |

Profile step 中主要 operator 累计耗时如下：

| Operator | Core | Count | Total (µs) | Ratio |
|---|---|---:|---:|---:|
| Transpose | AI_VECTOR_CORE | 187 | 2820.06 | 26.503% |
| Mul | AI_VECTOR_CORE | 221 | 1328.44 | 12.485% |
| MatMulV2 | AI_CORE | 104 | 1239.40 | 11.648% |
| Add | AI_VECTOR_CORE | 115 | 725.28 | 6.816% |
| LayerNormV3 | AI_VECTOR_CORE | 50 | 630.78 | 5.928% |
| SelectV2 | AI_VECTOR_CORE | 22 | 512.00 | 4.812% |
| SoftmaxV2 | AI_VECTOR_CORE | 24 | 486.80 | 4.575% |
| Slice | AI_VECTOR_CORE | 132 | 501.32 | 4.711% |

Kernel/API 证据显示 `launch` 1331 次、累计 8418.36 µs，`aclrtLaunchKernelWithHostArgs` 1331 次、累计 7178.24 µs；`aclnnCat`、`aclnnMatmul`、`aclnnMul` 是后续主要 Host API。任务类型累计为 AI_VECTOR_CORE 1155 个、8673.96 µs，AI_CORE 148 个、1579.18 µs，MIX_AIV 26 个、322.16 µs。

Trace 中没有 `DeviceToHost` 或 fallback 事件，`fallback_ops=[]`、`suspected_fallback_ops=[]`。检测到 H2D 事件主要来自输入/中间张量入设备；这是数据搬运证据，不等于 CPU fallback。`aten::scaled_dot_product_attention_math`、`aten::linear` 在 Host trace 中可见，但对应 NPU kernel/API 也存在，不能据此认定为 CPU 执行。

### 瓶颈判断

1. **算子粒度与布局变换**：Transpose 占 operator 设备时间 26.503%，是最高项；Mul、MatMulV2、LayerNormV3、SoftmaxV2 构成后续主要开销。
2. **Host launch 开销**：1331 次 kernel launch 的 Host API 累计时间显著，且单请求 device stage 中 Free（21.79 ms）高于 Computing（10.64 ms），说明该短序列单请求受调度/空闲间隙影响明显。
3. **数据搬运**：H2D 事件可见，但没有 D2H；正式 E2E 中后处理发生显式同步和结果回传，不能用 profiler 的 H2D 计数直接替代阶段计时。
4. **Fallback**：本轮 L1 trace 没有 CPU fallback 证据，暂不把 CPU trace 中的轻量 ATen 调度事件归为 fallback。

Profiling step 与正式 Benchmark 的 23.7063 ms E2E 均值不同，原因是 profiler 有采集和解析开销；Profiling 仅用于算子证据，不用于替换性能表。

## 与此前模型对比

此前结果同样采用 FP32、PyTorch Laya、Eager、10 warmup、100 formal、MHA Fast Path 关闭的主路径。不同模型的 encoder、输入长度和 `example_request.json` 可能不同，因此跨模型表只作本机部署基线；只有 SHARP-322M-MLX 与原生 SHARP-322M 使用相同结构、相同输入且转换张量与原生张量逐元素一致，才把数值差异作为同条件观察。

| 模型/配置 | CPU Mean (ms) | NPU Mean (ms) | CPU/NPU | NPU P95 (ms) | 备注 |
|---|---:|---:|---:|---:|---|
| SHARP-322M 原生 | 7645.03 | 23.1934 | 329.62× | 25.04 | 同一 322M native 请求；原报告未拆 phase |
| **SHARP-322M-MLX（本次）** | **7993.20** | **23.7063** | **337.18×** | **28.83** | 同权重/同请求对照；本次拆 phase |
| SHARP-421M 原生 | 9370.36 | 29.27 | 320.17× | 33.44 | 421M 原生请求 |
| SHARP-421M-MLX | 9639.04 | 27.7931 | 346.81× | 28.41 | MLX 请求与 421M 原生不完全相同 |

在相同 322M 请求的观察中，MLX 版本本次 CPU E2E 比原生记录高约 4.55%，NPU E2E 高约 2.21%；这属于不同运行时状态、HBM 常驻和进程启动条件下的基线差异，不能仅归因于 MLX 格式。421M 与 322M 的延迟差异也不能单独归因于参数量，因为 encoder、输入和请求不同。

原生 SHARP-322M 的 CPU Fast Path 补充结果为 7759.84 ms，较其 Slow Path 7645.03 ms 慢约 1.50%；本次 SHARP-322M-MLX 按统一主协议关闭 Fast Path，没有另起一轮 Fast Path 测试。

## 资源与安全记录

测试前检查到 8 个 NPU 健康，16 个 Chip 的 HBM 常驻占用持续存在；目标卡在正式 Benchmark 前 runtime 可用 HBM 5269.38 MiB，正式 Benchmark 后 3877.97 MiB。Profiling 期间 `npu-smi` 的目标卡 HBM 峰值记录约 61628/65536 MiB，运行结束后无 Benchmark/Profiling 相关进程。项目文件系统约 585 TiB 可用，Profiling 目录约 13 MiB。

本次没有终止其他用户或系统进程；仅启动和结束了本适配的 CPU/NPU 测试进程。完整 `npu-smi`、进程和磁盘快照见 `final_resource_check.txt`，Benchmark 过程中的逐次资源样本保存在 `npu.json`。

## 可复现命令

```bash
cd /home/naie/work/slai/user-fenfenhzong/finance_npu
PY=.venvs/sharp-laya-npu/bin/python

# 转换并逐张量校验
$PY models/sharp-322m-mlx/adaptation/convert_mlx_checkpoint.py --force

# AscendBridge 检查
$PY /home/naie/.local/share/ascendbridge/repo/adaptation/scripts/check_adaptation.py --adapt sharp_322m_mlx
$PY /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_322m_mlx/demo.py --dry-run
$PY /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_322m_mlx/demo.py --smoke-test --device npu:0

# 正确性
$PY models/sharp-322m-mlx/adaptation/predict_npu.py --device cpu --output models/sharp-322m-mlx/adaptation/cpu_result.json
$PY models/sharp-322m-mlx/adaptation/predict_npu.py --device npu:0 --output models/sharp-322m-mlx/adaptation/npu_result.json

# Benchmark（CPU/NPU 应在独立进程执行）
$PY models/sharp-322m-mlx/adaptation/benchmark/benchmark.py --device cpu --warmup 10 --repeats 100 --cpu-threads 4 --output models/sharp-322m-mlx/adaptation/benchmark/cpu.json
$PY models/sharp-322m-mlx/adaptation/benchmark/benchmark.py --device npu:0 --warmup 10 --repeats 100 --cpu-threads 4 --output models/sharp-322m-mlx/adaptation/benchmark/npu.json

# 独立 Profiling 与解析
$PY models/sharp-322m-mlx/adaptation/benchmark/profile_npu.py --output-dir models/sharp-322m-mlx/adaptation/benchmark/profiling
P=$(find models/sharp-322m-mlx/adaptation/benchmark/profiling/l1_profile -type f -name step_trace_time.csv -print -quit | xargs dirname)
$PY models/sharp-322m-mlx/adaptation/benchmark/profile_summary.py "$P" --output models/sharp-322m-mlx/adaptation/benchmark/profiling_manual_summary.json
$PY models/sharp-322m-mlx/adaptation/benchmark/analyze_profile.py "$P" --out-dir models/sharp-322m-mlx/adaptation/benchmark
```

## 产物索引

- [转换脚本](../convert_mlx_checkpoint.py)
- [AscendBridge 入口](</home/naie/.local/share/ascendbridge/repo/adaptations/sharp_322m_mlx/demo.py>)
- [转换清单](../conversion_manifest.json)
- [逐张量转换校验](../conversion_validation.json)
- [正确性 CPU JSON](../cpu_result.json)
- [正确性 NPU JSON](../npu_result.json)
- [正确性/原生对照](../validation_summary.json)
- [CPU Benchmark 原始数据](cpu.json)
- [NPU Benchmark 原始数据](npu.json)
- [Benchmark 汇总](summary.json)
- [Profiling 元数据](profiling/profile_metadata.json)
- [Profiling 聚合](profiling_manual_summary.json)
- [Profiling 分析](profiling_analysis.json)
- [Trace 分析](trace_analysis.json)
- [资源快照](final_resource_check.txt)
