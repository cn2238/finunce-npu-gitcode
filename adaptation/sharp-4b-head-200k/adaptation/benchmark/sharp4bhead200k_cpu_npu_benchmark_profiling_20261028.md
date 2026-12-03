# SHARP-4B-head-200k AscendBridge 部署、正确性、Benchmark 与 Profiling 报告

日期：2026-10-28 UTC  
项目：`/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`（与 `/home/naie/work/slai/user-fenfenhzong/finance_npu` 为同一 inode）  
模型：`ya9919/sharp-4b-head-200k`  
结果目录：`models/sharp-4b-head-200k/adaptation/benchmark/`

## 1. 结论

- 200k 决策头已从仓库实际下载并固定到 revision `6cca82b31597b0cc56a1c4e0595d39794781ae95`，不是 50k head、LoRA 包或随机权重。
- AscendBridge 独立适配 `sharp_4b_head_200k` 的 dry-run、CPU smoke、双 Chip NPU smoke 均通过；`.status.json` 为 `completed`，`check_adaptation.py --adapt sharp_4b_head_200k` 通过。
- 当前可用 HBM 为约 5.3–5.7 GiB/Chip，低于本模型单 Chip 约 8.46 GiB 的加载/运行需求。本轮没有重复无意义的单 Chip OOM 尝试，采用已验证的双逻辑 Chip 拓扑：`ASCEND_RT_VISIBLE_DEVICES=0,1`，进程内 `npu:0,npu:1`；文本层分布在两 Chip，visual 模块 CPU/meta offload。因此结果不能称为纯单 Chip NPU。
- 固定 `example_request.json`、2 个候选、BF16 backbone + FP32 head、Eager、`compile=False`、MHA Fast Path 关闭、10 次 warmup、100 次正式测试下，CPU E2E 均值为 **14966.016 ms**，双 Chip NPU E2E 均值为 **1014.580 ms**，CPU/NPU E2E 加速比 **14.7509×**。
- CPU/NPU 形式化请求和 4 个构造题目均 finite、概率和约为 1；固定请求的正式 100 次 choice 均为 `2`，四题 CPU/NPU choice 全部一致。公开 `qa_examples.json` 省略原始 household state，因此没有合法的完整标签，不能报告准确率。
- 独立 L1 Profiling 采集到两个设备的真实数据。`MatrixTriangularSolve` 两设备合计约 **943.491 ms、48 次**，约占算子设备时间 93%，是当前首要瓶颈。Trace 未发现有证据的 CPU fallback；`AiCPU` kernel 名称和 CPU dispatch 入口不单独等于 fallback。

## 2. 模型身份与协议核验

| 项目 | 实际值 |
|---|---|
| SHARP package | `ya9919/sharp-4b-head-200k` |
| package revision | `6cca82b31597b0cc56a1c4e0595d39794781ae95` |
| method | `head_only` |
| base | `Qwen/Qwen3.5-4B-Base` |
| base revision | `1001bb4d826a52d1f399e183466143f4da7b741b` |
| max length | 2048；本请求最大候选序列 169 token |
| backbone / head | BF16 / FP32 bias-free scalar head |
| attention | SDPA |
| pooling | 最后一个非 padding token，L2 normalize |
| feature round-trip | head-only 的 BF16 后转 FP32 |
| 输入语义 | 完整 state、question、全部候选和当前候选；无 chat template、无静默截断 |

200k 与 50k 的 head metadata、形状 `(1,2560)`、dtype 和 finite 检查均通过，但权重实际不同：200k head SHA-256 为 `09eccf0d...6d9f014`，50k 为 `d73485c7...d1014e`；最大绝对权重差 `0.04744189`，平均绝对差 `0.02736237`，L2 差 `1.48101985`。证据见 [`head_comparison.json`](head_comparison.json) 和 [`model_manifest.json`](model_manifest.json)。底座两个 safetensors 分片、tokenizer 和配置复用 50k 已缓存文件并再次记录哈希；本轮未修改任何原始权重。

官方 `qwen_decision.py` 保存在模型根目录。本轮 adaptation 副本仅增加显式双 Chip `device_map` 兼容逻辑（层 0–15→`npu:0`，层 16–31→`npu:1`，embedding→`npu:0`，norm/head→`npu:1`，visual→CPU），并解析实际 embedding 设备；提示构造、归一化、舍入、head 计算未改动。补丁说明见 [`PATCH_NOTES.md`](../PATCH_NOTES.md)。

## 3. 环境、设备与资源

环境快照见 [`environment.json`](environment.json) 和 [`resource_summary.json`](resource_summary.json)。本轮实际运行时：Python 3.12.13、aarch64、PyTorch 2.12.0+cpu、torch_npu 2.12.0、CANN 9.1.0、vendor Transformers 5.21.0、accelerate 1.15.0、tokenizers 0.23.3、safetensors 0.8.0。

设备侧 `npu-smi` 显示 8 个逻辑 NPU、16 个物理 Chip，健康状态均为 `OK`。背景 HBM 长期高占用，快照中各 Chip 已用约 59848–60226 MB（总 65536 MB），可用约 5310–5688 MB。CPU/NPU/Profiling 期间没有终止其他用户进程或系统服务；最终测试进程已退出。磁盘 `/model` 约 582 TiB 可用，Profiling 目录约 224 MiB。快照保存在 [`resource_snapshots/`](../resource_snapshots/)。

## 4. 题目与正确性

`example_request.json` 与 50k 版 SHA-256 均为 `453ab391...a1258`，作为正式性能输入。另用 [`functional_requests.json`](../functional_requests.json) 从公开四道题构造了四个明确 state，覆盖不同家庭状态；构造输入的 `reference_choice` 均为 `null`，没有把公开样例中属于其他 household 的参考答案移植成标签。

CPU/NPU 四题结果见 [`functional_cpu.json`](../functional_cpu.json)、[`functional_npu.json`](../functional_npu.json) 和 [`correctness.json`](correctness.json)：

| 检查 | 结果 |
|---|---:|
| 构造题目数 | 4 |
| CPU/NPU choice 一致 | 4/4 |
| 所有 logits/probabilities finite | 是 |
| 概率和 | 均在 1±1e-5 内 |
| 最大绝对 logit 差 | 0.01173365 |
| 最大绝对 probability 差 | 0.00086591 |
| token 长度 CPU/NPU 一致 | 4/4 |
| 完整真实标签可用 | 否 |

正式固定请求的 CPU 和 NPU 100 次均 finite，choice 集合均为 `{2}`；这说明重复运行稳定，但不等同于逐元素完全相等或准确率。

## 5. CPU/NPU Benchmark

脚本为 [`benchmark.py`](benchmark.py)，CPU 与 NPU 为独立进程，各自只加载一个预测器。CPU 固定 PyTorch threads=4、interop threads=4；NPU 使用 `ASCEND_RT_VISIBLE_DEVICES=0,1`，每轮在 `npu:0`、`npu:1` 上显式同步，确保跨 Chip 计算和最终 CPU 可消费输出完成。加载时间独立统计，不并入推理延迟。阶段定义为：preprocess（tokenize/pad）、forward（候选 backbone + head）、postprocess（softmax、choice、结果回传）和 E2E。

原始逐次记录：[`cpu.json`](cpu.json)、[`npu.json`](npu.json)；汇总：[`summary.json`](summary.json)。

| 设备/阶段 | Loading (ms) | Mean (ms) | Std (ms) | P50 (ms) | P95 (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| CPU preprocess | 5128.280 | 1.676 | 0.136 | 1.690 | 1.858 | 596.587 |
| CPU forward | — | 14964.155 | 587.651 | 15063.444 | 15830.253 | 0.0668 |
| CPU postprocess | — | 0.174 | 0.017 | 0.179 | 0.199 | 5757.910 |
| **CPU E2E** | **5128.280** | **14966.016** | **587.655** | **15065.235** | **15832.300** | **0.0668** |
| NPU preprocess | 6896.083 | 1.375 | 0.479 | 1.324 | 1.433 | 727.224 |
| NPU forward | — | 1012.584 | 2.003 | 1012.329 | 1013.561 | 0.9876 |
| NPU postprocess | — | 0.613 | 0.097 | 0.607 | 0.779 | 1630.629 |
| **NPU E2E（双 Chip）** | **6896.083** | **1014.580** | **2.112** | **1014.322** | **1015.483** | **0.9856** |

加速比定义为 CPU 平均延迟 / NPU 平均延迟：

| 阶段 | 加速比 |
|---|---:|
| preprocess | 1.2190× |
| forward | 14.7782× |
| postprocess | 0.2832× |
| **E2E** | **14.7509×** |

加载时间为 CPU 5128.280 ms、双 Chip NPU 6896.083 ms；由于设备拓扑不同，加载时间不用于稳态加速比。

## 6. 独立 NPU Profiling 与瓶颈

Profiling 使用 [`profile_npu.py`](profile_npu.py) 独立进程完成，未混入正式 Benchmark 计时：torch_npu L1、CPU+NPU activities、`record_shapes=True`、`profile_memory=False`，预热 3 次后采集 1 个完整请求。原始目录为 [`profiling/`](profiling/)，元数据为 [`profiling_metadata.json`](profiling_metadata.json)，CSV/SQLite 聚合为 [`profiling_analysis.json`](profiling_analysis.json) 和 [`profiling_analysis_custom.json`](profiling_analysis_custom.json)，Trace fallback 分析为 [`trace_analysis.json`](trace_analysis.json)。

关键证据：

- Profiling wall-clock request elapsed：1027.963 ms；step trace 两设备聚合 stage 1971.969 ms、compute 1014.799 ms、communication 0 ms。多设备统计相加不等同于请求 wall-clock。
- 两个设备均有采集目录；每设备 compute 约 505.597/509.202 ms。
- `MatrixTriangularSolve`：两设备各 24 次，设备 0 为 469.445 ms、设备 1 为 474.046 ms，合计 943.491 ms；kernel 名称为 `aclnnTriangularSolve_TriangularSolveAiCPU_MatrixTriangularSolve`，shape 为 `2,32,3,64,64;2,32,3,64,128`。
- 其他热点为 `MatMulV2` 15.898 ms、`Mul` 9.382 ms、`TransData` 5.919 ms、`Transpose` 5.800 ms（两设备合计）。API 侧 `launch` 505.907 ms、`aclrtLaunchKernelWithHostArgs` 494.924 ms、`aclnnMatmul` 306.169 ms、显式同步 API 339.630 ms；这些是嵌套/调度统计，不能与 wall-clock 直接相加归因。
- step trace 的 communication 为 0。Trace 的 D2H/H2D 计数均为 0；API CSV 仍记录 8 次 `aclrtMemcpy`、约 0.250 ms，因此“未观察到 D2H/H2D”不能解释为绝对没有搬运。
- Trace 统计 608395 个事件、NPU op 131 类、CPU op 79 类，`fallback_ops=[]`、`suspected_fallback_ops=[]`、`fallback_confidence=none`。`conv1d`、`linear`、`scaled_dot_product_attention` 是 CPU dispatch 入口，但其计算事件在 NPU；visual CPU/meta offload 是模块拓扑限制，不是文本计算 fallback 证据。

因此当前主要瓶颈是三角矩阵求解及其 AI CPU kernel，而不是已证实的文本 backbone CPU fallback。本轮只定位瓶颈，没有实施算子替换或算法优化。

## 7. 与既有模型的比较

本轮与 50k 使用相同底座 revision、输入哈希、候选数、精度、Eager、10/100 统计和双 Chip 拓扑，因此 50k↔200k 的稳态对照具备较好的条件一致性；其他模型属于不同架构或不同设备拓扑，不能直接把绝对延迟解释成参数量效应。

| 模型 | CPU E2E mean (ms) | NPU E2E mean (ms) | NPU 拓扑 | 精度/输入口径 |
|---|---:|---:|---|---|
| SHARP-322M native | 7645.03 | 23.19 | 单 `npu:0` | Laya encoder，FP32 |
| SHARP-322M-MLX | 7993.20 | 23.71 | 单 `npu:0` | Laya encoder，FP32 runtime |
| SHARP-421M native | 9370.36 | 29.27 | 单 `npu:0` | Laya encoder，FP32 |
| SHARP-421M-MLX | 9639.04 | 27.79 | 单 `npu:0` | Laya encoder，FP32 runtime |
| SHARP-4B-head-50k | 15106.812 | 1012.216 | 双 Chip + visual CPU/meta | Qwen3.5 backbone BF16 + FP32 head |
| **SHARP-4B-head-200k** | **14966.016** | **1014.580** | **双 Chip + visual CPU/meta** | **Qwen3.5 backbone BF16 + FP32 head** |

在同条件的 50k↔200k 对照中，200k CPU E2E 为 50k 的 0.99068（约低 0.93%），NPU E2E 为 1.00234（约高 0.23%），200k 的 CPU/NPU E2E 加速比为 14.7509×，50k 为 14.9245×。这只说明两次实测的稳态差异，不能把训练数据规模直接解释为推理计算量变化；两个版本的推理结构相同，实际 head 权重不同。

322M/421M 的单 Chip FP32 Laya 结果仅作历史参考，因架构、输入长度、候选数、精度和拓扑不同，不计算严格跨模型性能比值。

## 8. 可复现命令与产物索引

以下命令在已存在的 `.venvs/sharp-laya-npu` 环境执行；没有执行 `uv sync`、没有重新下载底座、没有修改原始权重：

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
export PYTHONPATH="$PWD/models/sharp-4b-head-200k/vendor:/usr/local/python3.12.13/lib/python3.12/site-packages:/home/naie/jpt_python/lib/python3.12/site-packages:${PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=.venvs/sharp-laya-npu/bin/python

# AscendBridge checks
$PY /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_4b_head_200k/demo.py --dry-run
ASCEND_RT_VISIBLE_DEVICES=0,1 $PY /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_4b_head_200k/demo.py --smoke-test --device npu:0,npu:1
$PY /home/naie/.local/share/ascendbridge/repo/adaptation/scripts/check_adaptation.py --adapt sharp_4b_head_200k

# Benchmark（两个命令应在独立进程执行）
$PY models/sharp-4b-head-200k/adaptation/benchmark/benchmark.py --device cpu --iterations 100 --warmup 10 --threads 4 --output models/sharp-4b-head-200k/adaptation/benchmark/cpu.json
ASCEND_RT_VISIBLE_DEVICES=0,1 $PY models/sharp-4b-head-200k/adaptation/benchmark/benchmark.py --device npu:0,npu:1 --iterations 100 --warmup 10 --threads 4 --output models/sharp-4b-head-200k/adaptation/benchmark/npu.json

# 独立 Profiling 与解析
ASCEND_RT_VISIBLE_DEVICES=0,1 $PY models/sharp-4b-head-200k/adaptation/benchmark/profile_npu.py
PROF=$(find models/sharp-4b-head-200k/adaptation/benchmark/profiling/l1_profile -type d -name ASCEND_PROFILER_OUTPUT | head -1)
$PY /home/naie/.local/share/ascendbridge/repo/benchmark/scripts/benchmark_tool.py profiling "$PROF" --deep -j -o models/sharp-4b-head-200k/adaptation/benchmark/profiling_analysis.json
$PY /home/naie/.local/share/ascendbridge/repo/benchmark/scripts/benchmark_tool.py trace "$(find "$PROF" -name trace_view.json | head -1)" -v -o models/sharp-4b-head-200k/adaptation/benchmark/trace_analysis.json
```

主要原始产物包括：`cpu.json`、`npu.json`、`summary.json`、`correctness.json`、`functional_cpu.json`、`functional_npu.json`、`model_manifest.json`、`environment.json`、`profiling/`、`profiling_metadata.json`、`profiling_analysis*.json`、`trace_analysis.json`、`resource_snapshots/`、`cpu_run.log`、`npu_run.log`、`profile_run.log` 以及 AscendBridge adaptation 目录中的 `demo.py`、`run_smoke.py`、`smoke_cpu.log`、`smoke_npu.log`、`.status.json`。

## 9. 未解决事项

1. 当前 HBM 背景占用阻止纯单 Chip 4B 部署；若设备资源释放，应另建独立目录补测，不能覆盖本报告双 Chip 结果。
2. 没有完整 ConsumptionQA state/label，当前只能报告构造题功能测试和 CPU/NPU 数值对照，不能声称官方测试集准确率。
3. `MatrixTriangularSolve` 的 AI CPU kernel 是首要性能瓶颈，但本轮按要求只做定位，未开展优化。
