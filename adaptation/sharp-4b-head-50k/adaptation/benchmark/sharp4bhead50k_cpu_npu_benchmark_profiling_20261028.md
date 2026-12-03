# SHARP-4B-head-50k CPU / Ascend NPU Benchmark 与 Profiling 报告

测试日期：2026-10-28 UTC  
项目目录：`/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`  
模型目录：`models/sharp-4b-head-50k`  
AscendBridge adaptation：`sharp_4b_head_50k`

## 1. 结论与适用范围

本次部署和性能测试的具体模型是 `ya9919/sharp-4b-head-50k` 的 `head_only` checkpoint，使用官方 `Qwen/Qwen3.5-4B-Base` 底座。CPU 推理在 4 线程上完成；NPU 推理使用逻辑 `npu:0,npu:1` 两个设备，文本 backbone 分布到两个 NPU，未使用的 Qwen visual 模块放在 CPU/meta。由于单 Chip 可用 HBM 不足，NPU 结果是**双 Chip + visual CPU/meta offload**，不能解释成纯单卡 NPU 结果。

在固定构造请求、10 次 warmup、100 次正式请求下：

- CPU E2E 平均延迟：`15106.812 ms`，P50 `15220.533 ms`，P95 `15935.773 ms`。
- NPU E2E 平均延迟：`1012.216 ms`，P50 `1011.821 ms`，P95 `1012.912 ms`。
- CPU/NPU E2E 平均延迟加速比：**14.9245×**；forward 加速比：**14.9568×**。
- NPU 正式 100 次全部完成、结果 finite，预测均为 `2`。
- `qa_examples.json` 只有题目和候选，缺少原始 household state；本次 `example_request.json` 是明确标注的构造请求，因此没有把本次输出包装成准确率。

这些数值只适用于本次输入长度、候选数、软件版本、双设备拓扑和测试时的 HBM 背景占用。它们不能直接与单卡、不同架构或不同输入协议的结果做无条件排名。

## 2. 模型、权重和官方协议

| 项目 | 实际值 |
|---|---|
| SHARP head | `ya9919/sharp-4b-head-50k`，revision `2cbe4fb9231da78d1b9ae3c71a4c52add2b9b6f8` |
| backbone | `Qwen/Qwen3.5-4B-Base`，revision `1001bb4d826a52d1f399e183466143f4da7b741b` |
| 方法 | `head_only`，共享标量决策头 |
| backbone 参数 | 4,659,865,088（738 个 tensor；主要为 BF16，索引总大小 9,319,828,056 bytes） |
| decision head | 2,560 个参数，shape `[1, 2560]`，FP32 |
| max length | 2048；不静默截断 |
| pooling | 最后一个非 padding token |
| 特征协议 | L2 归一化后 BF16 round-trip，再转 FP32 送入 head |
| attention | SDPA |
| 推理 | PyTorch Eager，`fast=False`，`compile=False`，MHA Fast Path 关闭 |
| 输入 | `models/sharp-4b-head-50k/example_request.json`，2 个候选，最大 token 数 169 |

未修改原始 head 或 backbone 权重，也没有重新下载模型、执行 `uv sync` 或量化。关键文件的 SHA-256、字节数和两个 safetensors 分片记录在 [`model_manifest.json`](model_manifest.json)；其中 head 为 `d73485c70dea692becb05c7f7ca5b047acc4aaefa2a8a280db8e638340d1014e`，backbone 两个分片分别为 `df547074dce70532a0493e5433152bd17a65efb89088cfabc2e7e2371a93d712`、`590fbaac095dd31db886c322d9d2f7df47777966391acf306ddddc3e4e3a15ef`。

## 3. 环境与适配

- Python：3.12.13，aarch64
- PyTorch：2.12.0+cpu
- torch_npu：2.12.0
- Transformers：5.21.0（模型目录 `vendor/`，用于 Qwen3.5 支持）
- CANN：9.1.0
- 设备：Ascend910_9382；8 个逻辑 NPU、16 个物理 Chip，健康状态均为 OK
- CPU benchmark：PyTorch threads=4、interop threads=4
- NPU benchmark：`ASCEND_RT_VISIBLE_DEVICES=0,1`

已运行独立 adaptation 检查，状态文件为 `/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_4b_head_50k/.status.json`，状态为 `completed`。CPU smoke 和双 Chip NPU smoke 均成功；两端使用真实加载的 Qwen backbone 和决策头，不是随机初始化。

单 Chip NPU 尝试因资源不足失败：当时每 Chip 可用约 5.14 GiB，而一次加载/运行申请约 8.46 GiB，证据和测试阶段限制已写入 adaptation 状态。之后采用双 Chip 文本 backbone 分布方案完成测试。

## 4. 请求和正确性

官方 `qa_examples.json` 省略了原始家庭状态和 respondent identifier，不能用其中记录答案作为构造 state 的标签。本次请求的 `qid` 为 `synthetic_active_credit_card`，用于功能、稳定性和延迟测试；它不是完整 ConsumptionQA 准确率评测。

CPU/NPU 对照结果来自 [`correctness.json`](correctness.json)：

| 项目 | CPU | NPU |
|---|---:|---:|
| choice | `2` | `2` |
| logits | `[-0.1291572, -0.0875867]` | `[-0.1263181, -0.0826237]` |
| probabilities | `[0.4896089, 0.5103911]` | `[0.4890781, 0.5109218]` |
| probability sum | 0.99999997 | 0.99999997 |
| finite | 是 | 是 |

最大绝对 logit 差为 `0.00496304`，最大绝对概率差为 `0.00053072`，离散 choice 一致。NPU 正式 100 次全部 finite 且 choice 集合为 `{2}`；没有有效 reference label，故不报告准确率。

## 5. Benchmark 方法

脚本为 [`benchmark.py`](benchmark.py)。CPU 和 NPU 在独立进程中各加载一次 Agent；模型加载时间不计入单次推理延迟。两端均 warmup 10 次，正式 100 次；一个请求包含完整的 2 个候选评分。计时阶段分为 preprocess、forward、postprocess 和 E2E。NPU 每次 forward 前后显式 `torch.npu.synchronize()`，E2E 结束也包含结果同步和 CPU 可消费的结构化输出。

### 5.1 性能结果

| 配置 | 加载时间 (ms) | 阶段 | Mean (ms) | Std (ms) | P50 (ms) | P95 (ms) | Throughput (req/s) |
|---|---:|---|---:|---:|---:|---:|---:|
| CPU, fast off | 4388.597 | preprocess | 1.677 | 0.128 | 1.694 | 1.871 | 596.306 |
| CPU, fast off | — | forward | 15104.938 | 654.527 | 15218.520 | 15933.927 | 0.0662 |
| CPU, fast off | — | postprocess | 0.184 | 0.021 | 0.190 | 0.214 | 5434.612 |
| CPU, fast off | — | **E2E** | **15106.812** | **654.535** | **15220.533** | **15935.773** | **0.0662** |
| NPU, dual-chip | 6773.199 | preprocess | 1.570 | 2.349 | 1.304 | 1.467 | 636.877 |
| NPU, dual-chip | — | forward | 1009.903 | 1.811 | 1009.754 | 1010.667 | 0.9902 |
| NPU, dual-chip | — | postprocess | 0.736 | 0.128 | 0.727 | 0.910 | 1358.622 |
| NPU, dual-chip | — | **E2E** | **1012.216** | **3.082** | **1011.821** | **1012.912** | **0.9879** |

原始逐次记录在 [`cpu.json`](cpu.json) 和 [`npu.json`](npu.json)，汇总在 [`summary.json`](summary.json)。

### 5.2 加速比

加速比定义为 CPU 平均延迟除以 NPU 平均延迟：

| 阶段 | CPU mean / NPU mean |
|---|---:|
| preprocess | 1.0680× |
| forward | **14.9568×** |
| postprocess | 0.2500× |
| E2E | **14.9245×** |

加载时间没有并入推理加速比：CPU 为 4388.597 ms，双 Chip NPU 为 6773.199 ms，二者加载拓扑不同，不能用来推断稳态吞吐。

## 6. 独立 NPU Profiling

Profiling 使用 [`profile_npu.py`](profile_npu.py) 独立进程完成，未将 profiling 计时混入正式 benchmark。配置为 torch_npu L1、CPU+NPU activities、`record_shapes=True`、`profile_memory=False`，warmup 3 次后采集 1 个完整请求。原始目录为 [`profiling/`](profiling/)，元数据、解析结果和 trace 分析分别为 [`profiling_metadata.json`](profiling_metadata.json)、[`profiling_analysis.json`](profiling_analysis.json)、[`trace_analysis.json`](trace_analysis.json)。

### 6.1 设备和 Host/Device 证据

- Profiling wall-clock elapsed：`1016.688 ms`；输出为 choice `2`。
- step trace 聚合记录：total `1896.947 ms`，compute `1009.741 ms`，communication `0 ms`。该 total 是两个 NPU 设备的设备侧记录聚合，不等同于 wall-clock。
- API calls：25,520；kernel rows：5,423。
- `launch` 总计约 `497.456 ms`，`aclrtLaunchKernelWithHostArgs` 总计约 `486.066 ms`。
- `aclnnMatmul` 总计约 `297.556 ms`；`aclrtSynchronizeStream` 总计约 `337.249 ms`。
- trace 中 D2H=0、H2D=0；当前采样未观察到独立的输入/输出数据搬运事件。

### 6.2 算子和 kernel 热点

两张 NPU 的 `MatrixTriangularSolve` 各约 `470.054 ms` 和 `468.027 ms`，合计约 `938.080 ms`，约占 op summary 总设备时间的 93%。其 kernel 名称为 `aclnnTriangularSolve_TriangularSolveAiCPU_MatrixTriangularSolve`，shape 记录为 `2,32,3,64,64;2,32,3,64,128`。随后是：

- `MatMulV2`：两设备合计约 15.85 ms；
- `Mul`：两设备合计约 9.42 ms；
- `TransData`：两设备合计约 5.86 ms；
- `Transpose`：两设备合计约 5.75 ms。

`AiCPU` 是该 kernel 名称中的运行实现标签；trace 同时记录 `linalg_solve_triangular` 的 NPU 计算事件。当前 trace 的 confirmed fallback=0、suspected fallback=0、fallback confidence=`none`。因此报告只把 `MatrixTriangularSolve` 作为主要算子瓶颈，不把名称中的 `AiCPU` 或 CPU dispatch 自动等同于 fallback。

trace 确实包含 CPU dispatch 类型 `conv1d`、`linear`、`scaled_dot_product_attention`，以及常规 `to/copy/transpose` 调度事件；这些事件本身不能证明模型计算回退。另一个明确的 CPU 路径是未参与文本 backbone 主计算的 visual 模块 CPU/meta offload，这是加载拓扑限制，需与算子 fallback 区分。

### 6.3 瓶颈判断

当前主要瓶颈为 triangular solve 相关实现，其设备侧时间远大于 MatMul、布局变换和普通逐元素算子；其次是大量 kernel launch/Host API，以及双设备模型分布带来的调度复杂度。本轮只完成定位，未修改算子、未替换实现、未启用 compile 或其他优化路径。

## 7. HBM、进程和磁盘

测试前、测试后和最终快照保存在 [`resource_snapshots/`](../resource_snapshots/)。16 个物理 Chip 均为健康 `OK`；背景 HBM 长期高占用，典型已用约 59.8–60.2 GiB/Chip，可用约 5.3–5.7 GiB/Chip。双 Chip 测试额外使用了 NPU 0 的两个 Chip，测试结束后测试进程已退出；最终 `npu-smi` 未发现运行中的 NPU 进程。`/model` 文件系统约有 584 TiB 可用空间，profiling 目录约 224 MiB。

本次没有终止其他用户进程或系统服务。最终进程、NPU 和磁盘快照分别为 `final_ps.txt`、`final_npu_smi.txt`、`final_df.txt`。

高 HBM 占用没有阻止本次双 Chip benchmark，但直接导致单 Chip OOM，并减少了更长输入、批量或并发测试的安全余量；因此资源背景是本次结果的重要限制条件。

## 8. 与既有 SHARP 结果的比较

下表只列本地已有报告的参考值。模型架构、权重来源、tokenizer、输入长度、候选数、精度和设备拓扑并不完全一致；除当前 4B 的 CPU/NPU 表内加速比外，不把跨模型数字作为严格同条件性能比值。

| 模型/来源 | CPU E2E mean (ms) | NPU E2E mean (ms) | NPU 拓扑 | 统计口径 |
|---|---:|---:|---|---|
| SHARP-322M native | 7645.03 | 23.19 | 单 `npu:0` | FP32，10 warmup/100 formal |
| SHARP-322M-MLX | 7993.20 | 23.71 | 单 `npu:0` | FP32 runtime from FP16 source |
| SHARP-421M native | 9370.36 | 29.27 | 单 `npu:0` | FP32，10 warmup/100 formal |
| SHARP-421M-MLX | 9639.04 | 27.79 | 单 `npu:0` | FP32 runtime from FP16 source |
| **SHARP-4B-head-50k（本次）** | **15106.81** | **1012.22** | **双 `npu:0,npu:1` + visual CPU/meta** | **BF16 backbone + FP32 head，10/100** |

322M/421M 参考值来自各自 adaptation benchmark/report；它们是 Laya encoder 类模型，而本次是 Qwen3.5 4B language backbone + scalar head，且本次 token 长度为 169、候选 batch 为 2，并受双 Chip 分布和高 HBM 占用影响。因此不能把 4B 的绝对延迟差直接归因于参数量，也不能将单卡结果与本次双卡结果计算为严格跨模型加速比。

## 9. 产物与复现命令

主要产物：

- [`benchmark.py`](benchmark.py)、[`profile_npu.py`](profile_npu.py)
- [`cpu.json`](cpu.json)、[`npu.json`](npu.json)、[`summary.json`](summary.json)、[`correctness.json`](correctness.json)
- [`profiling/`](profiling/)、[`profiling_analysis.json`](profiling_analysis.json)、[`trace_analysis.json`](trace_analysis.json)
- [`model_manifest.json`](model_manifest.json)、[`environment.json`](environment.json)
- [`resource_summary.json`](resource_summary.json)、[`resource_snapshots/`](../resource_snapshots/)
- [`cpu_run.log`](cpu_run.log)、[`npu_run.log`](npu_run.log)、[`profile_run.log`](profile_run.log)

复现 adaptation 检查：

```bash
cd /home/naie/.local/share/ascendbridge/repo
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  adaptation/scripts/check_adaptation.py \
  --adapt sharp_4b_head_50k
```

复现 benchmark（需要保留 CANN 环境、vendor 和原始 `PYTHONPATH` 配置）：

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  models/sharp-4b-head-50k/adaptation/benchmark/benchmark.py --device cpu --formal 100 --warmup 10
ASCEND_RT_VISIBLE_DEVICES=0,1 \
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  models/sharp-4b-head-50k/adaptation/benchmark/benchmark.py --device npu --formal 100 --warmup 10
```

复现独立 L1 Profiling：

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
ASCEND_RT_VISIBLE_DEVICES=0,1 \
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  models/sharp-4b-head-50k/adaptation/benchmark/profile_npu.py
```

## 10. 尚未完成和限制

1. 没有完整原始 ConsumptionQA state/label，因此没有本地实测准确率；当前只完成部署、固定请求功能验证、数值对照和性能基线。
2. 单 Chip 纯 NPU 由于当前 HBM 背景占用 OOM，未能建立单卡 4B 基线。
3. Profiling 的 `analysis.db` 仅包含 `StepTraceTime` 表，算子明细以 CSV/trace 为依据；未声称有 SQLite 算子表证据。
4. 本轮未做优化、未启用 compile/fast path，结果用于定位瓶颈和建立可复现基线。
