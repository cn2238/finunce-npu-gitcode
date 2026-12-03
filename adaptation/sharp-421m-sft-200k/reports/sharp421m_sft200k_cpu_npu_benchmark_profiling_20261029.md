# SHARP-421M-SFT-200k CPU / Ascend NPU Benchmark 与 Profiling 报告

- 测试日期：2026-10-29 UTC
- 模型：`ya9919/sharp-421m-sft-200k`
- 固定 revision：`e911ddb292bf94fedfddf24af40a1f8192b714c2`
- 结果目录：`models/sharp-421m-sft-200k/adaptation/benchmark/`

## 结论

目标 checkpoint 已通过 AscendBridge discovery、dry-run、NPU smoke、CPU/NPU correctness、CPU/NPU 10+100 benchmark 和独立 L1 profiling。CPU 100 次正式请求全部成功，平均 E2E **9777.273 ms**；NPU `npu:0` 100 次全部成功，平均 E2E **37.569 ms**。当前协议下 E2E 加速比为 **260.246×**，纯 forward 加速比为 **270.646×**。

目标仓库实际没有 `example_request.json`；本轮使用 `models/sharp-421m/example_request.json` 的原样合成请求，来源已在 `model_manifest.json` 记录。因此本轮是可复现部署基线，不能称为目标仓库自带请求测试。

## 1. 模型、环境与 AscendBridge

| 项目 | 实际值 |
|---|---|
| 模型 revision | `e911ddb292bf94fedfddf24af40a1f8192b714c2` |
| 权重 | `model.safetensors`，842,609,220 bytes，SHA-256 `56f5540188c93c880bbc4b3f041d2a6d756cc1b17551171ec745606ab394bf72` |
| 架构 | ModernBERT-large，28 层，hidden size 1024；原生 Laya 两层 decision head |
| 参数元素 | 421,293,830 |
| 推理 | PyTorch Laya + torch_npu，Eager，`compile=False`，`fast=False` |
| 精度 | BF16 autocast；checkpoint 参数存储 dtype 为 FP32 |
| MHA Fast Path | 关闭 |
| CPU 线程 | intra-op/inter-op 4 |
| Python / torch / transformers | 3.12.13 / 2.12.0+cpu / 4.57.6 |
| NPU | 8 个逻辑设备；npu-smi 显示 16 个物理 Chip，健康 OK |
| CANN | 9.1.0 |

AscendBridge 适配目录：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_sft_200k/`。dry-run、smoke 和最终规范检查均已实际执行；目标权重未修改。

## 2. 正确性

| 检查 | 结果 |
|---|---|
| choice 一致 | 4/4 |
| 正式请求稳定性 | CPU/NPU 均 100/100 输出哈希一致 |
| finite | CPU/NPU 全部 finite |
| 数值验收 | 误差已测量，数值验收尚未判定（无模型级阈值） |

| 请求 | CPU choice | NPU choice | 最大概率绝对差 |
|---:|---|---|---:|
| 0 | `1` | `1` | 0.0017 |
| 1 | `C` | `C` | 0.0040 |
| 2 | `1` | `1` | 0.0062 |
| 3 | `1` | `1` | 0.0045 |

没有完整真实 household state 与标签矩阵，因此不报告本轮任务准确率。配置中的 `choice:11+` 温度超出 Laya 运行时范围，按规则钳制到 0.5；warning 已保留。

## 3. CPU / NPU benchmark

协议为 10 次 warmup + 100 次 formal；加载时间单列。每次请求记录 preprocessing、pure forward、postprocessing、E2E 和未归属时间；NPU forward 前后同步。

| 指标 | CPU | NPU `npu:0` |
|---|---:|---:|
| Model Loading Time (ms) | 15895.304 | 12389.777 |
| Formal success | 100/100 | 100/100 |
| E2E mean (ms) | 9777.273 | 37.569 |
| E2E std (ms) | 203.006 | 5.114 |
| E2E P50 (ms) | 9742.636 | 33.851 |
| E2E P95 (ms) | 10118.397 | 47.549 |
| Pure forward mean (ms) | 9759.438 | 36.060 |
| Pure forward std (ms) | 202.328 | 4.778 |
| Pure forward P50 (ms) | 9729.728 | 32.487 |
| Pure forward P95 (ms) | 10092.222 | 45.635 |
| Preprocessing mean (ms) | 3.285 | 0.909 |
| Postprocessing mean (ms) | 0.791 | 0.135 |
| Unattributed mean (ms) | 13.758 | 0.466 |
| E2E throughput (req/s) | 0.102278 | 26.617472 |
| Forward throughput (req/s) | 0.102465 | 27.731745 |

加速比只在本模型、同一请求、同一 BF16/Eager 协议下计算：

- Forward mean speedup = `270.646260x`。
- E2E mean speedup = `260.246287x`。

## 4. 设备资源与负载

- NPU benchmark 开始时 16 个 Chip 的 HBM 使用为 **59848–60266 MiB**；结束时为 **59848–62957 MiB**。
- benchmark runtime 采样的 npu:0 约为 **60161.9 MiB used / 62740.0 MiB total**，约 **2578.1 MiB free**。
- npu-smi 测试前后健康均为 OK；benchmark/profiling 进程已结束。
- Profiling 原始文件约 **15.39 MiB**；项目盘约 580T 可用。

HBM 常驻占用显著减少可用余量，但本轮单卡、batch=1 未 OOM；不能把本轮结果解释为空闲设备峰值性能。

## 5. 独立 NPU Profiling

L1；CPU+NPU activities；3 次 warmup；1 次 active request；`record_shapes=True`；`profile_memory=False`。Profiling 数据不混入正式 benchmark。

- Step：1；Stage **78.5932 ms**；Computing **18.8862 ms**；Communication **0 ms**。
- API：7586 次；`launch` 2175 次、累计 13.4671 ms；`aclrtLaunchKernelWithHostArgs` 累计 11.4604 ms。
- Kernel rows：2175；不同名称 61；累计 Kernel Duration **18.8862 ms**。

| Kernel | 次数 | 累计 ms | 平均 us |
|---|---:|---:|---:|
| `aclnnInplaceCopy_CastAiCore_Cast` | 468 | 3.5633 | 7.614 |
| `aclnnCat_TransposeAiCore_Transpose` | 112 | 1.6441 | 14.680 |
| `aclnnInplaceCopy_TransposeAiCore_Transpose` | 58 | 1.1630 | 20.051 |
| `aclnnMul_MulAiCore_Mul` | 141 | 1.0510 | 7.454 |
| `aclnnAdd_AddAiCore_Add` | 145 | 1.0509 | 7.248 |
| `aclnnMatmul_MatMulCommon_MatMulV2` | 112 | 1.0504 | 9.378 |
| `aclnnLayerNormWithImplMode_LayerNormV3WithImplMode_LayerNormV3` | 62 | 1.0026 | 16.170 |
| `aclnnNeg_TransposeAiCore_Transpose` | 56 | 0.9475 | 16.920 |
| `aclnnSoftmax_SoftmaxAiCore_SoftmaxV2` | 30 | 0.8939 | 29.798 |
| `aclnnSWhere_SelectV2AiCore_SelectV2` | 28 | 0.7080 | 25.287 |

按算子类型累计热点：Transpose 4.9467 ms / 291 次、Cast 3.6092 ms / 492 次、Mul 1.8085 ms / 281 次、MatMulV2 1.2012 ms / 128 次、LayerNormV3 1.0026 ms / 62 次、SoftmaxV2 0.8939 ms / 30 次。Cast、布局转换和大量小算子调度是后续优化候选；本轮未优化。

AscendBridge trace：38525 个事件、101 种 NPU op、79 种 CPU op；H2D 3，D2H 0，命名 fallback 0，suspected fallback 0。CPU dispatch entry 或 AI_CPU 名称不能单独证明非预期 CPU fallback；无命名 fallback 也不能证明完全没有 staging。当前证据显示主要算子有真实 NPU kernel，并存在少量 H2D。

## 6. 与 SHARP-421M、SHARP-322M 对比

目标本轮为 BF16 autocast，历史报告为 FP32，且请求和输入长度不同，因此不计算跨模型加速比。

| 模型 / 结果 | 精度 | CPU mean ms | NPU mean ms | Warmup + formal |
|---|---|---:|---:|---|
| 本轮 SHARP-421M-SFT-200k | BF16 autocast | 9777.273 | 37.569 | 10 + 100 |
| SHARP-421M 历史报告 | FP32 | 9370.36 | 29.27 | 10 + 100 |
| SHARP-322M 历史报告 | FP32 | 7645.03 | 23.19 | 10 + 100 |

历史参考：`models/sharp-421m/reports/benchmark_20261027.md`、`models/sharp-322m/benchmark/summary.json`。它们可作量级参考，不能用于本轮 BF16 与 FP32 之间的严格跨模型归因。

## 7. 关键产物

- 状态：`models/sharp-421m-sft-200k/adaptation/benchmark/status.json`
- Manifest：`models/sharp-421m-sft-200k/adaptation/benchmark/model_manifest.json`
- 环境：`models/sharp-421m-sft-200k/adaptation/benchmark/environment.json`
- 正确性：`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`
- Benchmark：`cpu.json`、`npu.json`、`cpu_progress.json`、`npu_progress.json`、运行日志
- Profiling 元数据与分析：`profiling_metadata.json`、`profiling_analysis.json`
- AscendBridge 解析：`ascendbridge_profiling_clean.json`、`ascendbridge_trace_clean.json`
- 原始 Profiling：`models/sharp-421m-sft-200k/adaptation/benchmark/profiling/`
- 脚本：`benchmark.py`、`correctness.py`、`profile_npu.py`、`profile_summary.py`

## 8. 可复现命令与限制

使用现有 `.venvs/sharp-laya-npu`、CANN 9.1.0 和本地 checkpoint；不执行 `uv sync`，不重新下载模型。

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
source .venvs/sharp-laya-npu/bin/activate
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python models/sharp-421m-sft-200k/adaptation/benchmark/correctness.py --device cpu --output models/sharp-421m-sft-200k/adaptation/benchmark/correctness_cpu.json
ASCEND_RT_VISIBLE_DEVICES=0 python models/sharp-421m-sft-200k/adaptation/benchmark/correctness.py --device npu:0 --output models/sharp-421m-sft-200k/adaptation/benchmark/correctness_npu.json
python models/sharp-421m-sft-200k/adaptation/benchmark/benchmark.py --device cpu --precision bf16 --warmup 10 --repeats 100 --output models/sharp-421m-sft-200k/adaptation/benchmark/cpu.json
ASCEND_RT_VISIBLE_DEVICES=0 python models/sharp-421m-sft-200k/adaptation/benchmark/benchmark.py --device npu:0 --precision bf16 --warmup 10 --repeats 100 --output models/sharp-421m-sft-200k/adaptation/benchmark/npu.json
ASCEND_RT_VISIBLE_DEVICES=0 python models/sharp-421m-sft-200k/adaptation/benchmark/profile_npu.py --output models/sharp-421m-sft-200k/adaptation/benchmark/profiling_metadata.json --profile-dir models/sharp-421m-sft-200k/adaptation/benchmark/profiling
```

- 未执行 CPU 原生 Fast Path 对照；未做性能优化、算子替换或图模式下沉。
- 没有完整真实 household state + label 数据集，未报告任务准确率。
- 目标仓库缺少自带 example request，使用本地 SHARP-421M 合成请求。
- CANN owner、allocator padding 和温度钳制 warning 已保留在日志中。
