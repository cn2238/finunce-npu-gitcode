# SHARP-9B LoRA-200k CPU/NPU Benchmark 与 Profiling 报告

测试对象是 `ya9919/sharp-9b`，结果来自本机实际执行，日期为 2026-10-29。报告目录为 `models/sharp-9b/adaptation/benchmark/`；原始逐次数据、日志和 Profiling 原始目录均保留。

## 结论摘要

- CPU 和 Ascend NPU 均完成 **10 次 warmup + 100 次正式请求**，错误数均为 0。
- CPU 纯前向平均 **77476.741915 ms**，NPU 四逻辑设备纯前向平均 **1656.718952 ms**，平均前向加速比 **46.7652x**。
- CPU E2E 平均 **77481.099337 ms**，NPU E2E 平均 **1658.817773 ms**，E2E 加速比 **46.7086x**；NPU 完整请求吞吐 **0.602839 req/s**。
- NPU 结果是 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3` 的四逻辑设备结果。主机有 8 个逻辑 NPU、16 个物理 Chip，HBM 预占约 59.8–60.2 GiB/Chip，因此没有声称单 Chip 性能。
- 静态 map 将第 24–31 层标为 CPU/meta 暂存；执行 hook 观察到这些层的输入/输出仍在 NPU，未观察到 CPU 文本层 forward。Profiling 明确观察到搬运、同步和 host 开销，不能把这次结果称为纯 NPU。
- CPU/NPU 四个构造输入的 choice 一致率为 4/4，输出 finite、概率和及 token 顺序检查通过；最大绝对 logit 差为 0.0164686441，最大绝对 probability 差为 0.0064076781。由于没有有依据的 9B 模型级误差阈值，数值验收状态保留为 **“误差已测量，数值验收尚未判定”**。
- 公开 `qa_examples.json` 缺少原始 household state，不能计算真实任务准确率。

## 模型、权重和环境

| 项目 | 实际值 |
|---|---|
| SHARP 包 | `ya9919/sharp-9b`，revision `13d2f1e13cf5d40f2aaaac7846db6cff1b67e9e0` |
| 底座 | `Qwen/Qwen3.5-9B`，revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| 规模 | 32 层，hidden size 4096，底座权重 19,306,216,416 bytes |
| LoRA | 18,112,512 参数，未 merge，实际 adapter dtype 为 FP32，finite |
| 决策头 | shape `[1,4096]`，FP32，finite |
| 固定请求 | `example_request.json`，SHA-256 `453ab3915f93a0624509ed71d36ac3467bcaede971e214ecba7f037d5aaa1258` |
| Python | 3.12.13，aarch64；torch 2.12.0+cpu，torch_npu 2.12.0，Transformers 4.57.6 |
| 运行协议 | BF16 backbone；LoRA FP32；归一化 hidden feature FP32；head FP32；SDPA；Eager；`compile=False`；MHA Fast Path 关闭；`use_cache=False`；max length 2048 |

底座分片和包文件的 SHA-256、大小、adapter tensor metadata、head metadata 已写入 [`model_manifest.json`](model_manifest.json)。没有重新下载其他模型、没有执行 `uv sync`、没有修改原始权重。

AscendBridge `dry-run`、四逻辑设备 NPU smoke、完整 `check_adaptation.py --adapt sharp_9b` 均通过，最终检查日志见 [`check_adaptation_final.log`](check_adaptation_final.log)，状态见 `/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_9b/.status.json`。状态文件中的 discovery、dry-run、smoke、benchmark 和 profiling 均为 `passed`。

## 测试方法和正确性

CPU 与 NPU 在独立进程中各加载一个 predictor，使用同一请求和候选顺序。每次完整请求都包含预处理、所有候选的 forward 和后处理；模型加载单独计时。CPU 使用 intra-op/inter-op threads=4。NPU 计时前后同步 `npu:0,npu:1,npu:2,npu:3`，覆盖 CPU/meta 暂存和最终输出。

四个构造输入的结果如下：

| 项目 | 结果 |
|---|---:|
| choice 一致 | 4/4（100%） |
| 全部 finite | 是 |
| 概率和绝对误差容限 | `1e-5`，全部满足 |
| token 长度 | 165、164、158、169；CPU/NPU 逐题一致 |
| 最大绝对 logit 差 | 0.0164686441 |
| 最大绝对 probability 差 | 0.0064076781 |
| 数值验收 | 误差已测量，数值验收尚未判定 |
| 真实标签/准确率 | 不可用；构造输入 `reference_choice=null` |

正式重复请求中 CPU、NPU 均保持 choice 稳定且输出 finite。adapter 独立诊断记录 304 个目标模块的 hook 调用；禁用 adapter 会显著改变 logits（CPU 最大约 1.72447，NPU 最大约 1.72429），恢复启用后输出恢复匹配。诊断结果见 `../adapter_diagnostic_cpu.json`、`../adapter_diagnostic_npu.json`。

## Benchmark 结果

统计均来自 100 次正式请求；P50/P95 为正式样本百分位数，吞吐为完整 E2E 请求吞吐。

| 阶段 | CPU mean ± std (ms) | CPU P50 / P95 (ms) | CPU min / max (ms) | CPU 吞吐 (req/s) | NPU mean ± std (ms) | NPU P50 / P95 (ms) | NPU min / max (ms) | NPU 吞吐 (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| preprocessing | 3.978082 ± 2.782909 | 2.860200 / 11.682106 | 2.267420 / 13.607120 | 251.377421 | 1.501048 ± 0.577540 | 1.363705 / 2.015899 | 1.274070 / 6.813530 | 666.201002 |
| forward | 77476.741915 ± 602.903390 | 77440.734510 / 78656.195814 | 76306.441780 / 79839.155570 | 0.012907 | 1656.718952 ± 31.379545 | 1655.316030 / 1705.220088 | 1531.453060 / 1766.437430 | 0.603603 |
| postprocessing | 0.338160 ± 0.226352 | 0.263880 / 0.968877 | 0.203790 / 1.451720 | 2957.181745 | 0.590415 ± 0.104703 | 0.549490 / 0.838110 | 0.494410 / 1.054690 | 1693.723369 |
| **E2E** | **77481.099337 ± 603.318254** | **77443.611860 / 78662.274216** | **76309.830800 / 79843.242360** | **0.012906** | **1658.817773 ± 31.187049** | **1657.296510 / 1707.047536** | **1533.457890 / 1768.653430** | **0.602839** |

模型加载时间单独记录：CPU **6281.669750 ms**，NPU **8402.892380 ms**。NPU 首次 warmup 仍包含一次约 9970 ms 的初始化/编译影响，但该样本没有进入正式 100 次统计。

由正式平均值计算：

- 前向 speedup = `77476.741915 / 1656.718952` = **46.765169x**。
- E2E speedup = `77481.099337 / 1658.817773` = **46.708626x**。
- 吞吐提升 = `0.602839 / 0.012906` = **46.708626x**。

## NPU 拓扑和资源

实际运行配置为 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`，逻辑设备 `npu:0,npu:1,npu:2,npu:3`。第 0–5 层在 npu:0，第 6–11 层在 npu:1，第 12–17 层在 npu:2，第 18–23 层在 npu:3；第 24–31 层参数标记为 CPU/meta，hook 记录其输入/输出为 NPU。embedding 在 npu:0，norm 和决策头在 npu:3；visual 与 lm_head 为 CPU 暂存，文本题不使用 visual。

逐层证据和完整 `hf_device_map` 见 [`topology.json`](topology.json) 与 [`execution_topology.json`](execution_topology.json)。

测试期间没有终止其他用户进程或系统服务。资源快照见 [`resource_summary.json`](resource_summary.json)：

- 16 个物理 Chip 均健康；Benchmark 前后 HBM 约 59845–60226 MB/Chip（约 58.4–58.8 GiB），变化很小，说明高 HBM 占用是持续的外部基线。
- CPU benchmark 前后可用内存约 690 GiB；NPU benchmark 前后可用内存约 690 GiB。
- 根 overlay 为 10G，总使用约 7.0G，可用约 3.1G；Profiling 后仍为约 70% 使用率。
- 最终快照显示项目盘挂载 `/model` 可用约 581T（42% 使用），根 overlay 可用约 3.1G，inode 使用约 1%；Profiling 文件写入独立 benchmark 目录。正式 benchmark 和 profiling 进程结束后无残留 `benchmark.py`/`profile_npu.py` 进程。

## 独立 L1 Profiling

Profiling 在独立进程完成，未混入正式 benchmark：CPU+NPU activities、`record_shapes=True`、`profile_memory=False`、3 次 warmup、1 次采集，四个逻辑 NPU 均同步。原始目录见 [`profiling/l1_profile/`](profiling/l1_profile/)，元数据见 [`profiling_metadata.json`](profiling_metadata.json)，解析见 [`profiling_analysis_custom.json`](profiling_analysis_custom.json)。profile wall-clock 为 **1984.011970 ms**，profile 内前向 elapsed 为 **1715.015600 ms**，输出 choice 为 2，max tokens 为 169。

主要证据：

- `MatrixTriangularSolve` 共 48 次、总 **948.596571 ms**，kernel 名为 `aclnnTriangularSolve_TriangularSolveAiCPU_MatrixTriangularSolve`，Core Type=`AI_CPU`。按设备：npu:0 22 次/435.541240 ms/91.718%，npu:1 8 次/158.046598 ms/90.957%，npu:2 10 次/197.535367 ms/92.176%，npu:3 8 次/157.473366 ms/90.946%。
- 其他 kernel：`MatMulV2` 27.744773 ms/553 次，`Mul` 8.712037 ms/667 次，Cast 4.832397 ms/816 次，TransData 3.973380 ms/24 次。
- Host/API：`aclrtSynchronizeStream` 718.098800 ms，`aclrtSetDevice` 347.862330 ms，`aclrtMemcpy` 506.529630 ms；API 分组同步约 721.956780 ms、Memcpy 506.905560 ms、kernel launch 87.951840 ms。
- Step trace 四设备累计 Computing **1036.077834 ms**，Preparing **2311.081500 ms**，Free **2952.506352 ms**，Communication CSV 为 0；这些是多设备累计/嵌套统计，不能直接相加当作 E2E。
- trace 中没有名称匹配的 fallback 事件（0），但这不能证明没有搬运或 CPU staging。观察到 190 次显式 `aclrtMemcpy`、1409 次 `aten::copy_`、2858 次 `aten::to`；方向无法由当前 trace 对每一事件可靠区分。
- 日志显示 `causal_conv1d` 未安装而使用 reference PyTorch implementation，`flash-linear-attention` 未安装而使用 reference implementation；这是本轮基线事实，不是优化结果。

`AI_CPU` kernel 名称本身不能单独证明发生了非预期 CPU fallback；结合 hook 和静态 map，只能确认 host orchestration、CPU/meta 权重暂存及设备搬运开销。详细边界见 [`trace_analysis.json`](trace_analysis.json)。

## 与历史模型对比

以下数字直接读取各模型 `adaptation/benchmark/{cpu,npu}.json`；SHARP-421M-MLX、322M-MLX 使用其原有 `phase_metrics` 口径，9B 使用本轮 `stage_stats` 口径，均为正式样本 E2E 平均。不同底座、输入 token 长度、拓扑和 offload 存在时，不计算跨模型 speedup。

| 模型/变体 | CPU E2E mean (ms) | NPU E2E mean (ms) | formal | 拓扑/口径说明 |
|---|---:|---:|---:|---|
| SHARP-9B LoRA-200k（本轮） | 77481.099 | 1658.818 | 100 | CPU；NPU 四逻辑设备 0–3；本轮 BF16+FP32 LoRA/head |
| SHARP-421M-MLX | 9639.041 | 27.793 | 100 | 历史 MLX 转换源；NPU 为 npu:0；不可与本轮直接比 |
| SHARP-322M-MLX | 7993.196 | 23.706 | 100 | 历史 MLX 转换源；NPU 为 npu:0；不可与本轮直接比 |
| SHARP-4B head-50k | 15106.812 | 1012.216 | 100 | 历史 2 逻辑 NPU；head 变体 |
| SHARP-4B head-200k | 14966.016 | 1014.580 | 100 | 历史 2 逻辑 NPU；head 变体 |
| SHARP-4B LoRA-50k | 14932.271 | 1609.511 | 100 | 历史 2 逻辑 NPU；LoRA 变体 |
| SHARP-4B LoRA-200k | 15391.672 | 1380.054 | 20 | 只有 10 warmup + 20 formal，不能当作 100 |

历史原始文件路径和所有阶段统计已写入 [`summary.json`](summary.json)。表中只做事实对照；不同模型的数值差异不能单独归因于参数量。

## 可复现命令与产物索引

在项目根目录、已存在 `.venvs/sharp-laya-npu` 环境中执行。NPU 命令需要 CANN 的 `PYTHONPATH`，本轮使用的运行时路径已记录在 `environment_npu.json`：

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
VENV=.venvs/sharp-laya-npu
$VENV/bin/python models/sharp-9b/adaptation/benchmark/benchmark.py --device cpu --warmup 10 --iterations 100 --threads 4 --row-batch-size 1 --candidate-batch-size 2 --tag cpu_10w100f --output models/sharp-9b/adaptation/benchmark/cpu.json --progress-output models/sharp-9b/adaptation/benchmark/cpu_progress.json
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 $VENV/bin/python models/sharp-9b/adaptation/benchmark/benchmark.py --device npu:0,npu:1,npu:2,npu:3 --warmup 10 --iterations 100 --threads 4 --row-batch-size 1 --candidate-batch-size 2 --tag npu_4chip_10w100f --output models/sharp-9b/adaptation/benchmark/npu.json --progress-output models/sharp-9b/adaptation/benchmark/npu_progress.json
$VENV/bin/python models/sharp-9b/adaptation/benchmark/build_manifest.py
python models/sharp-9b/adaptation/benchmark/build_topology.py
python models/sharp-9b/adaptation/benchmark/build_summary.py
python models/sharp-9b/adaptation/benchmark/analyze_profile_9b.py
```

关键产物：

- `cpu.json`、`npu.json`、`cpu_run.log`、`npu_run.log`、`*_progress.json`
- `correctness.json`、`numerical_acceptance.json`、`adapter_diagnostic_*.json`
- `model_manifest.json`、`execution_topology.json`、`topology.json`
- `profiling_metadata.json`、`profiling_analysis_custom.json`、`trace_analysis.json`、`profiling/`
- `resource_summary.json` 与 `resource_snapshots/`
- `/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_9b/.status.json`

本轮未测 CPU Fast Path 开启结果、未测单 Chip、未取得真实标签，也未进行任何性能优化；这些限制不改变已完成的 10+100 基线数据。
