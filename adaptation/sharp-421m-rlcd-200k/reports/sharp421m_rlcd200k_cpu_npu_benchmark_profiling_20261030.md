# SHARP-421M RLCD-200k AscendBridge CPU/NPU Benchmark 与 L1 Profiling 报告

日期：2026-10-30  
目标模型：`ya9919/sharp-421m-rlcd-200k`  
固定 revision：`77bea118927a359325b12d9da20deb339a628900`

## 结论与状态

本轮只处理 RLCD-200k checkpoint，没有训练、量化、算子替换、图编译、融合或自动调优。查重确认此前没有该 checkpoint 的完整部署、正确性、10+100 benchmark 和独立 profiling 成果；父模型 SFT-200k 与 RLCD-50k 只作为事实对照。目标权重已从 `hf-mirror.com` 固定 revision 下载，SHA-256 与提示词给定值一致。

AscendBridge discovery、dry-run、CPU smoke、NPU smoke 以及最终完整规范检查均通过。CPU/NPU 各完成 10 次 warmup + 100 次正式请求，均 100/100 成功；随后在独立进程完成 L1 profiling。功能/finite/choice 正确性通过；概率误差已测量，但没有模型级阈值，数值验收保持“尚未判定”；没有完整 household state 和标签，未报告真实任务准确率。

| 状态项 | 结果 |
|---|---|
| 权重身份、哈希、严格加载 | 通过 |
| AscendBridge 部署与完整检查 | 通过 |
| CPU/NPU 功能 smoke | 通过 |
| 跨设备 choice/finite/稳定性 | 通过 |
| 数值验收 | 未判定（无适用模型级阈值） |
| 真实任务准确率 | 未测试（无完整 state/标签） |
| CPU/NPU benchmark | 通过，100/100 formal each |
| L1 profiling 采集与 raw 解析 | 通过 |

## 查重、身份与权重

- 当前仓库没有 `models/sharp-421m-rlcd-200k/` 的既有完成记录；AscendBridge 之前没有 `sharp_421m_rlcd_200k` adaptation。历史目录中的 SFT-200k、RLCD-50k、421M-MLX 等不被当作本目标结果。
- release metadata 旧名：`ya9919/laya-finance-matched-sft-rlcd-200k`；当前固定仓库名：`ya9919/sharp-421m-rlcd-200k`。二者关系记录于 manifest。
- `model.safetensors`：842,609,220 bytes；SHA-256：`cb4302fde9e01cd00817ffa7e0e7c19d758b2818e15214c679d3a7dec4b6e73b`。
- safetensors：206 tensors、421,293,830 参数元素、存储 dtype `torch.float16`、全部 finite。
- Agent 严格加载：missing keys=0、unexpected keys=0；加载后参数 dtype 为 `torch.float32`，CPU 参数设备为 `cpu`，NPU 参数设备为 `npu:0`。
- 配置实际为 `answerdotai/ModernBERT-large`、28 层、原生两层 decision head、`max_len=632`、`head_max_len=212`、`amp_dtype=bf16`。没有沿用 RLCD-50k 的 `max_len=622`。

证据：`model_manifest.json`、`model_load_validation.json`、`model_load_validation.log`、目标目录 README/release metadata/config。

## 环境、设备与协议

- 工作路径：`/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`；历史路径 `/home/naie/work/slai/user-fenfenhzong/finance_npu` 解析到同一工作区。
- Python 3.12.13；PyTorch 2.12.0+cpu；torch_npu 2.12.0；CANN 9.1.0；运行环境为 `.venvs/sharp-laya-npu`。
- CPU 与 NPU 均使用原生 PyTorch Laya Agent，Eager，`compile=False`，`fast=False`，Transformer MHA Fast Path 关闭；CPU intra/inter-op threads 均为 4；两端使用相同 BF16 autocast。BF16 autocast 不等同于所有算子均为 BF16。
- NPU 使用单逻辑设备 `npu:0`，参数未 offload 或多卡切分。运行前后快照表明 8 个逻辑 NPU 健康、16 个物理 Chip；`npu:0` 对应首个物理 chip `0000:9D:00.0`。测试时背景 HBM 约 59–60GiB/Chip，未发生 OOM；约 580T 磁盘可用。未终止其他用户或系统进程。
- 请求仓库没有 `example_request.json`，复用了 `models/sharp-421m/example_request.json` 的未修改副本，SHA-256：`3bb1451ad33e4039fb907c9bd6f0d6be21b46c4f2ef20669771f1367c127a42f`。CPU/NPU 的候选顺序、输入 token 数和截断语义由 correctness 原始 JSON 保存。

证据：`environment.json`、`resource_start.txt`、`resource_end.txt`、`model_manifest.json`。

## 原生 temperature 与语义

`rl_agent_config.json` 的 `choice:11+` 原始 temperature 是 `0.10058280825614929`。未修改的 `laya.agent.Agent` runtime 将其按 `[0.5, 5.0]` 钳制为 `0.5` 并发出 “Treat confidence from the affected entries as uncalibrated” warning。固定三选项 benchmark 不触发该分支；正确性中的 11 选项诊断请求触发该分支。共享 runtime/config 未被修改。

证据：`temperature_check.json`、`temperature_check.log`、`correctness_cpu.json`、`correctness_npu.json`。

## 正确性验证

固定 benchmark 请求、3 个不同文本/候选数量构造请求、1 个 11 选项 temperature 诊断请求，共 5 个。CPU/NPU choice 序列均为 `1, C, 1, 1, 1`；choice 一致率 5/5；全部输出 finite。公开 `Agent.predict` 结果中的 probabilities 以四位小数返回，以下是该可观测结果的最大绝对误差 **0.0093**，不是未四舍五入 logits 的误差。当前没有该 checkpoint 的模型级数值阈值，因此记录“误差已测量，数值验收尚未判定”。正式 benchmark 的 100 次输出在每台设备内 hash 稳定。公开 QA 例题没有完整 household state 和本机标签，未移植答案作为真值，也未报告任务准确率。

证据：`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`、`summary.json`。

## CPU/NPU Benchmark（10 warmup + 100 formal）

加载时间单独计量；warmup 不进入统计。E2E 包含预处理、同步后的纯 forward、后处理和未归属开销；NPU 每次请求前后均 `torch.npu.synchronize()`。吞吐分母为 100 次成功 formal 请求的 E2E 总时间，阶段耗时倒数不称为完整系统吞吐。

| 指标 | CPU | NPU `npu:0` | CPU/NPU |
|---|---:|---:|---:|
| Model loading time (ms) | 13251.190 | 6076.328 | — |
| E2E mean (ms) | 9266.181 | 34.513 | **268.483×** |
| E2E std (ms) | 203.462 | 1.575 | — |
| E2E P50 (ms) | 9250.652 | 33.797 | — |
| E2E P95 (ms) | 9569.213 | 36.380 | — |
| E2E min/max (ms) | 8921.811 / 10495.451 | 32.905 / 41.030 | — |
| Forward mean (ms) | 9249.369 | 33.127 | **279.210×** |
| Forward std (ms) | 203.388 | 1.520 | — |
| Forward P50/P95 (ms) | 9234.839 / 9546.087 | 32.419 / 34.930 | — |
| Preprocess mean (ms) | 2.927 | 0.861 | — |
| Postprocess mean (ms) | 0.633 | 0.103 | — |
| Unattributed mean (ms) | 13.253 | 0.423 | — |
| Throughput (request/s) | 0.107919 | 28.974520 | **268.483×** |
| Formal success | 100/100 | 100/100 | — |

逐次数据、warmup、错误列表、资源结束快照和 output hash 保存在 `cpu.json`、`npu.json`、`cpu_progress.json`、`npu_progress.json` 和对应日志中。

## 独立 L1 NPU profiling

Profiling 与正式 benchmark 使用独立进程，协议为 CPU+NPU activities、L1、3 次 warmup、1 次 active request、`record_shapes=True`、`profile_memory=False`，请求前后同步。明确的 wall-clock 边界如下：

| 区间 | 实测时间 |
|---|---:|
| 模型加载（单列） | 5171.418 ms |
| 3 次 profiling warmup | 551.633 ms |
| profiler 初始化 | 1.608 ms |
| profiler start | 119.627 ms |
| 同步 active request | 83.732 ms |
| `prof.step()`（含 CANN 数据处理触发） | 5721.617 ms |
| `prof.stop()`/export 返回 | 0.070 ms |
| profiling session 总 wall-clock | 5926.661 ms |

`profiling_session_wall_ms` 包含 profiler step/解析开销，不可替代正式 benchmark 延迟；只有 `active_request_wall_ms` 是采集区间内的同步请求间隔。

真实 raw 目录 `profiling/` 约 19MB，包含 `kernel_details.csv`、`op_statistic.csv`、`operator_details.csv`、`api_statistic.csv`、`step_trace_time.csv`、`task_time.csv`、`trace_view.json`、SQLite `analysis.db` 与 `ascend_pytorch_profiler_0.db`。

- kernel rows **2175**、unique kernel names **61**、kernel duration 合计 **18717.96µs**。
- Step Stage **80731.25µs**；Computing **18717.96µs**；Preparing **3150.50µs**；Communication **0µs**；Free **62013.02µs**。
- 主要 kernel（累计）：Cast 3637.84µs/468 次；Cat/Transpose 1565.76µs/112 次；LayerNormV3 1130.92µs/62 次；Add 1068.08µs/145 次；Transpose copy 1062.00µs/58 次；MatMulV2 1045.24µs/112 次；Mul 1024.86µs/141 次；Neg/Transpose 950.36µs/56 次；SoftmaxV2 798.70µs/30 次。
- Trace 共 38,525 events、337 个 timed names；H2D 3、D2H 3；名称中没有 `fallback` 事件。`aten::to` 599 次、`aten::copy_` 516 次、`empty_strided` 480 次、`_to_copy` 478 次，支持存在 staging/准备/拷贝路径，但不足以确认 CPU fallback 或 offload。无命名 fallback 也不能证明不存在 fallback。
- `task_time.csv` 共 2186 行，名称解析没有可用 task type 字段；因此 task type 分布标为未知。AscendBridge 仓库没有可用 `benchmark/scripts/benchmark_tool.py` 入口，本轮保留了本地 raw CSV/SQLite/trace 解析，不把工具覆盖不足误报为采集失败。

证据：`profiling_metadata.json`、`profiling_analysis.json`、`profile_run.log`、`profile_summary.log`、`profiling/`。

## 与历史模型事实对照

历史原始 JSON 的请求 SHA、BF16/Eager/fast=False/compile=False/MHA Fast Path 关闭、CPU 4 threads、`npu:0` 和 10+100 口径一致，因此以下仅作事实对照；不同轮次 HBM 背景、进程负载、缓存状态可能不同，不作训练方法的因果归因。

| 模型 | CPU E2E mean (ms) | NPU E2E mean (ms) | 自身 CPU/NPU E2E speedup |
|---|---:|---:|---:|
| RLCD-200k（本轮） | 9266.181 | 34.513 | 268.483× |
| SFT-200k（历史） | 9777.273 | 37.569 | 260.246× |
| RLCD-50k（历史） | 9859.920 | 34.390 | 286.707× |
| SFT-50k（历史） | 9549.163 | 34.426 | 277.381× |

历史 JSON：`models/sharp-421m-sft-200k/adaptation/benchmark/{cpu,npu}.json`、`models/sharp-421m-rlcd-50k/adaptation/benchmark/{cpu,npu}.json`、`models/sharp-421m-sft-50k/adaptation/benchmark/{cpu,npu}.json`。所有模型均为约 421M native Laya encoder/head；仅在这些配置一致的范围内列出事实比值，不将 RLCD 训练规模直接解释为推理性能原因。

## AscendBridge 阶段与复现命令

实际 adaptation：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_rlcd_200k/`。`get_model_info.py` discovery、`demo.py --dry-run`、CPU/NPU smoke 和最终命令 `check_adaptation.py --adapt sharp_421m_rlcd_200k` 均有原始日志；最终检查返回 `[check] ✅ adaptations/sharp_421m_rlcd_200k`。状态文件为 `.status.json`，但部署/功能/数值验收/benchmark/profiling 仍按本报告分别标记。

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
export PYTHONPATH=$PWD/src/laya
PY=$PWD/.venvs/sharp-laya-npu/bin/python
AD=/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_rlcd_200k
B=models/sharp-421m-rlcd-200k/adaptation/benchmark
export HF_ENDPOINT=https://hf-mirror.com

$PY /home/naie/.local/share/ascendbridge/repo/scripts/get_model_info.py ya9919/sharp-421m-rlcd-200k
$PY $AD/demo.py --dry-run
$PY $AD/demo.py --smoke-test --device cpu
$PY $AD/demo.py --smoke-test --device npu:0
$PY $B/correctness.py --device cpu --output $B/correctness_cpu.json
$PY $B/correctness.py --device npu:0 --output $B/correctness_npu.json
$PY $B/benchmark.py --device cpu --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/cpu.json --progress $B/cpu_progress.json
$PY $B/benchmark.py --device npu:0 --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/npu.json --progress $B/npu_progress.json
$PY $B/profile_npu.py --output $B/profiling_metadata.json --profile-dir $B/profiling
$PY $B/profile_summary.py $B/profiling $B/profiling_analysis.json
$PY /home/naie/.local/share/ascendbridge/repo/adaptation/scripts/check_adaptation.py --adapt sharp_421m_rlcd_200k
```

## 产物路径与未完成事项

- 报告：`models/sharp-421m-rlcd-200k/adaptation/benchmark/benchmark_report.md`。
- 身份/环境/资源：`model_manifest.json`、`model_load_validation.json`、`environment.json`、`resource_start.txt`、`resource_end.txt`。
- 正确性：`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`、`temperature_check.json`。
- Benchmark：`cpu.json`、`npu.json`、`summary.json`、progress 文件与日志。
- Profiling：`profiling/`、`profiling_metadata.json`、`profiling_analysis.json`、profile 日志。
- AscendBridge：`ascendbridge_discovery.json`、`ascendbridge_discovery.log`、adaptation `demo.py`、smoke 日志、`check_adaptation.log`、`.status.json`。

本轮未执行 CPU Fast Path 对照、FP32 对照、性能优化、图编译、量化、训练或自动调优；这些不属于本轮目标。
