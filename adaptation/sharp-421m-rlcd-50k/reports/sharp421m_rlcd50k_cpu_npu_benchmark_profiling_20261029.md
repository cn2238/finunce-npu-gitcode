# SHARP-421M RLCD-50k CPU/NPU Benchmark 与 L1 Profiling

日期：2026-10-29  
模型：`ya9919/sharp-421m-rlcd-50k`  
固定 revision：`0b0a3a9ed8ecea6388f2f879ec9013739888c7df`

## 结论与完成状态

本轮只处理 RLCD-50k checkpoint，没有训练、量化、算子替换、图编译、融合或自动调优。目标权重已独立下载并核验 SHA-256，AscendBridge discovery、dry-run、CPU smoke、NPU smoke 和完整 adaptation 检查通过。CPU/NPU 均完成 10 次 warmup + 100 次正式请求，正式请求均为 100/100 成功；随后在独立进程完成 L1 NPU profiling。

正式 benchmark 的 E2E 平均延迟为 CPU **9859.920 ms**、NPU **34.390 ms**，CPU/NPU E2E 加速比 **286.707×**；纯 forward 平均加速比 **297.801×**。这些数字来自 `cpu.json`、`npu.json` 的 100 次 formal 数据，profiling 计时未混入其中。

状态分别为：部署/功能检查 **通过**；权重身份与加载验证 **通过**；正确性 **通过（choice/finite/稳定性）**；数值验收 **未判定（没有本模型阈值）**；真实任务准确率 **未测试（没有完整 household state 与标签）**；benchmark **通过**；profiling 采集与 raw 解析 **通过**。

## 查重与模型身份

- 查重时未发现 `models/sharp-421m-rlcd-50k/` 或 `/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_rlcd_50k/` 的既有完成成果；父模型 SFT-50k adaptation 未被当作本模型结果。
- release metadata 的旧名为 `ya9919/laya-finance-matched-sft-rlcd-50k`，当前下载身份为 `ya9919/sharp-421m-rlcd-50k`；两者按 release metadata 核对为同一模型身份别名。
- 权重：`model.safetensors`，842,609,220 bytes，SHA-256：`437299c7b051247d3c0470e9437fcf89bb76bfee8b6a1af0b56f0f84eb7b210d`。
- safetensors 统计：206 个 tensor、421,293,830 个参数元素、存储 dtype `torch.float16`、参数 finite。`model_load_validation.json` 记录了实际 CPU Agent 加载：missing keys=0、unexpected keys=0，并确认原生 Agent 的 `load_state_dict(..., strict=True)` 成功。
- 运行时加载参数 dtype 为 `torch.float32`；CPU/NPU 外层使用 native release metadata 要求的 BF16 autocast，不把所有计算错误写成 BF16。
- 配置核对：`answerdotai/ModernBERT-large`、28 层 encoder、2 层原生 Laya decision head、`max_len=622`、`head_max_len=212`、`amp_dtype=bf16`。
- 目标仓库没有 `example_request.json`。本轮复用 `models/sharp-421m/example_request.json` 的未修改副本，SHA-256 为 `3bb1451ad33e4039fb907c9bd6f0d6be21b46c4f2ef20669771f1367c127a42f`，来源已写入 manifest。

## 环境、设备和协议

- 实际工作路径：`/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`；`/home/naie/work/slai/user-fenfenhzong/finance_npu` 解析到同一工作区。
- Python 3.12.13；PyTorch 2.12.0+cpu；torch_npu 2.12.0；Transformers 4.57.6；CANN 9.1.0。
- CPU 与 NPU 都是 PyTorch Laya 原生 Agent，Eager，`compile=False`，`fast=False`，Transformer MHA Fast Path 关闭；CPU intra/inter-op threads 均为 4；CPU/NPU 使用相同 BF16 autocast。
- NPU 正式测试选用 `npu:0`，参数设备记录为 `npu:0`，没有 offload 或多卡切分。`npu-smi` 显示 8 个逻辑 NPU、16 个物理 Chip，健康状态均 OK；`npu:0` 对应 runtime 设备 0（`npu-smi` 的 NPU 0 / 首个物理 Chip PCI `0000:9D:00.0`）。其余 chip 的背景 HBM 占用也被保存到 `environment.json`/`resource_start.txt`、`resource_end.txt`。
- 运行前后检查了进程、HBM 和磁盘；磁盘约 580T 可用。按提示词要求没有终止其他用户或系统进程。测试结束无遗留 benchmark/profiling 进程。
- HBM 背景占用约 59–60 GiB/Chip，降低了可用余量但本轮未 OOM；该负载是结果解释条件，不能与空闲设备结果直接等同。

## Temperature 与原生推理语义

`rl_agent_config.json` 的 `choice:11+` 原始 temperature 为 `0.10058280825614929`。未修改的 `laya.agent.Agent` runtime 接受范围为 `[0.5, 5.0]`，实际值被钳制为 `0.5`，并产生 warning：“Treat confidence from the affected entries as uncalibrated”。固定三选项 benchmark 请求不触发该分支；11 选项正确性诊断触发。原始值、有效值、warning 和 runtime 证据在 `temperature_check.json` 与日志中保存。

## 正确性验证

固定请求、3 个不同文本长度/候选数量的构造请求和 1 个 11 选项诊断请求，共 5 个请求。CPU/NPU 均成功，choice 序列两端均为 `1, C, 1, 1, 1`，choice 一致率 5/5，所有输出 finite；正式 benchmark 的每次输出也 finite 且每设备内部哈希稳定。

跨设备概率差异使用保存的未四舍五入可观测结果计算：最大概率绝对误差 **0.0105**。当前没有适用于该 checkpoint 的模型级数值阈值，因此结论为“误差已测量，数值验收尚未判定”。公开 QA 示例没有完整 household state 和本机标签，未报告任务准确率。

## CPU/NPU Benchmark（10 warmup + 100 formal）

模型加载只计一次，和正式请求分开；warmup 不进入统计。E2E 包含预处理、同步后的完整 forward、后处理及未归属开销；NPU 每次请求前后调用 `torch.npu.synchronize()`。吞吐为 100 次成功请求除以 formal E2E 总时间。

| 指标 | CPU | NPU `npu:0` | CPU/NPU |
|---|---:|---:|---:|
| Model loading time (ms) | 4857.377 | 11981.866 | — |
| E2E mean (ms) | 9859.920 | 34.390 | **286.707×** |
| E2E std (ms) | 196.742 | 0.748 | — |
| E2E P50 (ms) | 9811.049 | 34.185 | — |
| E2E P95 (ms) | 10205.226 | 35.980 | — |
| E2E min/max (ms) | 9531.329 / 10601.677 | 33.673 / 37.441 | — |
| Forward mean (ms) | 9841.604 | 33.048 | **297.801×** |
| Forward std (ms) | 195.891 | 0.727 | — |
| Forward P50/P95 (ms) | 9788.795 / 10181.751 | 32.853 / 34.582 | — |
| Preprocess mean (ms) | 3.079 | 0.840 | — |
| Postprocess mean (ms) | 0.640 | 0.099 | — |
| Unattributed mean (ms) | 14.597 | 0.404 | — |
| Throughput (request/s) | 0.101421 | 29.078012 | 286.707× |
| Formal success | 100/100 | 100/100 | — |

逐次记录、warmup、错误列表、资源结束快照和 output hash 在 `cpu.json`、`npu.json`、`cpu_progress.json`、`npu_progress.json` 及对应日志中。

## 独立 L1 NPU profiling

Profiling 在 benchmark 结束后由独立进程执行，未复用 benchmark 计时。配置为 CPU+NPU activities、L1、3 次 warmup、1 次 active request、`record_shapes=True`、`profile_memory=False`，边界前后同步；profile active request 的 wall-clock 为 **6038.981 ms**（包含 profiler 开销，不可替代正式 E2E）。

真实 raw 证据位于 `adaptation/benchmark/profiling/`，包括 `kernel_details.csv`、`op_statistic.csv`、`operator_details.csv`、`api_statistic.csv`、`step_trace_time.csv`、`task_time.csv`、trace JSON、SQLite 数据库和原始日志。解析结果 `profiling_analysis.json` 显示：

- kernel rows **2175**，不同 kernel 名称 **61**，kernel 累计 **19157.66 us**。
- Step Stage **50450.00 us**；Computing **19157.66 us**；Preparing **3864.75 us**；Communication **0**；Free **31292.14 us**。
- 主要累计 kernel：Cast 3771.20 us/468 次；Transpose 1684.80 us/112 次；LayerNormV3 1122.34 us/62 次；Transpose copy 1065.76 us/58 次；Add 1056.18 us/145 次；MatMulV2 1049.50 us/112 次；Mul 1028.18 us/141 次；SoftmaxV2 802.40 us/30 次。
- trace 共 38,525 events、337 个 timed names；H2D 3、D2H 3；名称中没有 `fallback` 事件。
- trace 还记录 `aten::to` 599 次、`aten::copy_` 516 次、`aten::empty_strided` 480 次、`aten::_to_copy` 478 次，以及大量 `empty_tensor`/host API。它们支持存在准备/拷贝路径，但没有证据确认发生了 CPU fallback 或 offload；“无命名 fallback”也不能证明没有 staging。
- AscendBridge 仓库中未发现 `benchmark/scripts/benchmark_tool.py` 入口，本轮保留了该尝试的错误日志；结论以 Ascend torch_npu 真实生成的 raw CSV/SQLite/trace 及本地解析脚本为准。采集成功与工具解析覆盖不足已区分记录。

有证据支持的后续候选是检查 Cast/Transpose 数量和 host copy/staging 路径；本轮不执行优化。

## 与已完成 SFT 模型对照

SFT-50k 与 SFT-200k 的权重哈希、原始 JSON 位于 `models/sharp-421m-sft-50k/adaptation/benchmark/` 与 `models/sharp-421m-sft-200k/adaptation/benchmark/`。RLCD-50k 与 SFT-50k 具备相同的模型规模、encoder/head 配置、BF16 autocast、Eager、`compile=False`、`fast=False`、MHA Fast Path 关闭、CPU 4 threads、`npu:0`、10+100 协议和请求哈希，因此可以做事实层对照；RLCD 与 SFT 是不同 checkpoint，不能把延迟变化直接归因于 RLCD 训练方法。

| 模型 | CPU E2E mean (ms) | NPU E2E mean (ms) | 自身 CPU/NPU E2E speedup |
|---|---:|---:|---:|
| RLCD-50k（本轮） | 9859.920 | 34.390 | 286.707× |
| SFT-50k（历史） | 9549.163 | 34.426 | 277.381× |
| SFT-200k（历史） | 9777.273 | 37.569 | 260.246× |

请求哈希和统计口径一致，但不同轮次 HBM 背景、加载时缓存和进程负载不完全相同；表格只用于事实对照，不给出训练阶段造成性能变化的因果结论。CPU Fast Path 对照、FP32 对照和性能优化不在本轮范围内。

## AscendBridge 及产物

适配目录：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_rlcd_50k/`。`check_adaptation.py --adapt sharp_421m_rlcd_50k` 实际返回通过；`.status.json` 记录 discovery、dry-run、smoke、correctness、benchmark、profiling 阶段。

本模型所有交付产物：

- 身份、权重和配置：[model_manifest.json](../adaptation/benchmark/model_manifest.json)、`environment.json`、`resource_start.txt`、`resource_end.txt`。
- 正确性：`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`、`temperature_check.json`。
- Benchmark：`cpu.json`、`npu.json`、`summary.json`、逐次 progress 和日志。
- Profiling：`profiling/`、`profiling_metadata.json`、`profiling_analysis.json`、`profile_run.log`、`profile_summary.log`。
- AscendBridge 证据：`output.txt`、`smoke_cpu.log`、`smoke_npu.log`、`check_adaptation.log`。

## 可复现命令

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
export PYTHONPATH=$PWD/src/laya
PY=$PWD/.venvs/sharp-laya-npu/bin/python
AD=/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_rlcd_50k

$PY $AD/demo.py --dry-run
$PY $AD/demo.py --smoke-test --device cpu
$PY $AD/demo.py --smoke-test --device npu:0
$PY models/sharp-421m-rlcd-50k/adaptation/benchmark/correctness.py --device cpu --output models/sharp-421m-rlcd-50k/adaptation/benchmark/correctness_cpu.json
$PY models/sharp-421m-rlcd-50k/adaptation/benchmark/correctness.py --device npu:0 --output models/sharp-421m-rlcd-50k/adaptation/benchmark/correctness_npu.json
$PY models/sharp-421m-rlcd-50k/adaptation/benchmark/benchmark.py --device cpu --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output models/sharp-421m-rlcd-50k/adaptation/benchmark/cpu.json --progress models/sharp-421m-rlcd-50k/adaptation/benchmark/cpu_progress.json
$PY models/sharp-421m-rlcd-50k/adaptation/benchmark/benchmark.py --device npu:0 --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output models/sharp-421m-rlcd-50k/adaptation/benchmark/npu.json --progress models/sharp-421m-rlcd-50k/adaptation/benchmark/npu_progress.json
$PY models/sharp-421m-rlcd-50k/adaptation/benchmark/profile_npu.py --output models/sharp-421m-rlcd-50k/adaptation/benchmark/profiling_metadata.json --profile-dir models/sharp-421m-rlcd-50k/adaptation/benchmark/profiling
$PY models/sharp-421m-rlcd-50k/adaptation/benchmark/profile_summary.py models/sharp-421m-rlcd-50k/adaptation/benchmark/profiling models/sharp-421m-rlcd-50k/adaptation/benchmark/profiling_analysis.json
$PY /home/naie/.local/share/ascendbridge/repo/adaptation/scripts/check_adaptation.py --adapt sharp_421m_rlcd_50k
```

命令依赖当前 `.venvs/sharp-laya-npu`、CANN 9.1 环境和 `PYTHONPATH`；未执行 `uv sync`，未重新下载父模型或底座。
