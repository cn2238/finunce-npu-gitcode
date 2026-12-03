# SHARP-421M-CE-200k AscendBridge CPU/NPU Benchmark 与 L1 Profiling 报告

日期：2026-10-30  
目标模型：`ya9919/sharp-421m-ce-200k`  
固定 revision：`cac34f4da673f83ffd146ff30df605b27637a6f4`

## 结论与状态

本轮完成 CE-200k 原生 Laya 模型的 AscendBridge 部署、正确性验证、CPU/NPU 基线和独立 L1 Profiling。没有训练、量化、算子替换、图编译、算子融合或自动调优，也没有修改原始权重。目标 checkpoint 从 `hf-mirror.com` 下载并固定到上述 revision；权重 SHA-256 为 `60ab8aaa16653e9f2e1c99edf7dfe22aaed0afebdde5f5e7ef2512925d7f48aa`。

CPU/NPU 均完成 10 次 warmup + 100 次 formal，100/100 成功；输出 finite，formal 输出在每台设备内稳定。5 个 correctness 请求的 choice 一致率为 5/5，最大可观测 probability 绝对误差为 0.0077。由于没有模型级数值阈值，数值精度只记录误差，不判定为通过或失败。

| 状态项 | 结果 |
|---|---|
| 权重身份、SHA-256、strict load | 通过 |
| AscendBridge discovery/dry-run | 通过（元数据由 hf-mirror API 固定 revision 记录） |
| CPU/NPU smoke | 通过，参数分别在 cpu 与 npu:0 |
| choice/finite/稳定性 | 通过，5/5 choice match |
| 数值精度验收 | 未判定（无适用模型级阈值） |
| CPU/NPU benchmark | 通过，100/100 formal each |
| 独立 L1 profiling | 通过，raw CSV/SQLite/trace 已保存 |
| 最终规范检查 | 通过：`[check] ✅ adaptations/sharp_421m_ce_200k` |

## 模型身份、配置与权重

- 本地目录：`models/sharp-421m-ce-200k`；模型仓库：`ya9919/sharp-421m-ce-200k`；revision：`cac34f4da673f83ffd146ff30df605b27637a6f4`。
- `model.safetensors`：60ab8aaa16653e9f2e1c99edf7dfe22aaed0afebdde5f5e7ef2512925d7f48aa，842,609,220 bytes；206 tensors、421,293,830 参数元素；存储 dtype `torch.float16`，全部 finite。
- strict load：missing keys=0，unexpected keys=0；Laya Agent 加载参数 dtype 为 `torch.float32`。
- 实际 encoder 配置为 ModernBERT-large、28 层、hidden size 1024、16 heads；`max_len=632`、`head_max_len=212`、`head_layers=2`、`amp_dtype=bf16`。
- release metadata 的旧 model id 为 `ya9919/laya-finance-matched-sft-continued-200k`；这只是元数据身份，当前测试以固定仓库 identity 为准。

证据：`model_manifest.json`、`model_load_validation.json`、`release_metadata.json`、`encoder/config.json`、`rl_agent_config.json`。

## 环境与测试协议

- 工作路径：`/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`；Python 3.12.13；PyTorch `2.12.0+cpu`；torch_npu `2.12.0`；CANN 9.1.0。
- CPU 与 NPU 使用原生 PyTorch Laya Agent、Eager、`compile=False`、`fast=False`，Transformer MHA Fast Path 关闭；CPU threads=4；两端统一 BF16 autocast。
- NPU 为单逻辑设备 `npu:0`，每次请求前后 `torch.npu.synchronize()`；加载、预处理、纯 forward、后处理和未归属时间分别记录。模型加载时间不计入 formal 延迟。
- 目标仓库没有 `example_request.json`，复用未修改的 `models/sharp-421m-rlcd-200k/example_request.json`，SHA-256 `3bb1451ad33e4039fb907c9bd6f0d6be21b46c4f2ef20669771f1367c127a42f`，以保持与历史模型相同输入协议。
- 测试期间 8 个逻辑 NPU 健康、16 个物理 Chip；HBM 背景约 59–60 GiB/Chip，未发生 OOM；磁盘约 579T 可用；没有终止其他用户或系统进程。

证据：`environment.json`、`resource_start.txt`、`resource_end.txt`、`model_manifest.json`。

## Temperature 与运行时语义

`choice:11+` 原始 temperature 为 `0.10058280825614929`。未修改的 `laya.agent.Agent` 将其按 `[0.5, 5.0]` 钳制为 `0.5` 并发出 warning；固定三选项 benchmark 不触发该分支，11 选项 correctness 请求记录了该 warning。共享 runtime/config 未被修改。

## 正确性验证

测试请求包括 example_request、不同文本/候选数量请求和 11 选项 temperature 诊断请求，共 5 个。CPU/NPU choice 序列均为 `1, C, 1, 1, 1`，choice 一致率 5/5，全部输出 finite。公开 API 返回四位小数 probabilities，最大绝对误差 `0.0077`；没有模型级阈值，因此数值验收保持“尚未判定”。正式 benchmark 的 100 次输出在每台设备内 hash 稳定；没有完整 household 标签，未报告真实任务准确率。

证据：`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`、`temperature_check.json`。

## CPU/NPU Benchmark（10 warmup + 100 formal）

| 指标 | CPU | NPU `npu:0` | CPU/NPU |
|---|---:|---:|---:|
| Model loading time (ms) | 5820.157 | 6870.756 | — |
| E2E mean (ms) | 9695.057 | 37.539 | **258.269×** |
| E2E std (ms) | 127.838 | 4.829 | — |
| E2E P50 (ms) | 9691.292 | 35.845 | — |
| E2E P95 (ms) | 9872.652 | 47.873 | — |
| E2E min/max (ms) | 9368.646 / 10044.050 | 32.624 / 55.132 | — |
| Forward mean (ms) | 9678.093 | 35.988 | **268.929×** |
| Forward std (ms) | 128.006 | 4.478 | — |
| Forward P50/P95 (ms) | 9674.811 / 9860.008 | 34.444 / 44.617 | — |
| Preprocess mean (ms) | 2.891 | 0.953 | — |
| Postprocess mean (ms) | 0.767 | 0.134 | — |
| Unattributed mean (ms) | 13.307 | 0.464 | — |
| Throughput (request/s) | 0.103145 | 26.639280 | **258.269×** |
| Formal success | 100/100 | 100/100 | — |

E2E throughput 分母为 100 次成功 formal 请求的总 E2E 时间；阶段倒数只用于拆解，不称为完整系统吞吐。所有逐次数据、warmup、错误、资源快照和 output hash 保存在 `cpu.json`、`npu.json`、progress JSON 与日志中。

## 独立 L1 NPU Profiling

Profiling 使用独立进程，配置为 CPU+NPU activities、L1、3 次手动 warmup、1 次 active request、`record_shapes=True`、`profile_memory=False`，请求前后同步。正式 benchmark 计时与 profiling 计时完全分开。

| 区间 | 实测时间 |
|---|---:|
| 模型加载（Profiling 进程） | 6759.061 ms |
| 3 次 profiling warmup | 577.422 ms |
| profiler 初始化 | 1.643 ms |
| profiler start | 120.096 ms |
| 同步 active request | 54.599 ms |
| `prof.step()` | 5798.941 ms |
| `prof.stop()`/export 返回 | 0.117 ms |
| profiling session 总 wall-clock | 5975.403 ms |

`profiling_session_wall_ms` 包含 profiler step/解析开销，不可替代 benchmark 延迟；active request wall-clock 才是采集区间内的同步请求间隔。raw profiling 目录约 15.4 MiB，包含 `api_statistic.csv`、`kernel_details.csv`、`op_statistic.csv`、`operator_details.csv`、`step_trace_time.csv`、`task_time.csv`、`trace_view.json`、`analysis.db` 和 `ascend_pytorch_profiler_0.db`。

### 真实算子与时间证据

- kernel rows **2175**、unique kernel names **61**、kernel duration 合计 **19282.98 μs**。
- Step Stage **52179.25 μs**；Computing **19282.98 μs**；Preparing **3289.75 μs**；Communication **0.00 μs**；Free **32896.28 μs**。
- Top kernel 累计时间：aclnnInplaceCopy_CastAiCore_Cast 3732.12 μs/468 次; aclnnCat_TransposeAiCore_Transpose 1590.08 μs/112 次; aclnnInplaceCopy_TransposeAiCore_Transpose 1247.50 μs/58 次; aclnnAdd_AddAiCore_Add 1179.32 μs/145 次; aclnnLayerNormWithImplMode_LayerNormV3WithImplMode_LayerNormV3 1109.78 μs/62 次; aclnnMul_MulAiCore_Mul 1089.70 μs/141 次; aclnnMatmul_MatMulCommon_MatMulV2 1050.80 μs/112 次; aclnnNeg_TransposeAiCore_Transpose 932.30 μs/56 次。
- Trace 共 38,525 events、337 个 timed names；分析得到 H2D 3、D2H 3 事件。`aten::to`、`aten::copy_`、`empty_strided`、`_to_copy` 等事件支持存在 staging/准备/拷贝路径。
- trace 中没有名称含 `fallback` 的事件；这不能证明不存在 fallback。当前 CSV/SQLite/trace 没有足够的显式关联证据把某个算子判定为 CPU fallback 或 offload，因此结论为“未确认”，不作绝对排除。
- `task_time.csv` 共 2,186 行，但本版本导出的 task type 字段未提供可用分类；raw 文件保留供后续工具分析。主要潜在瓶颈是 Cast、Transpose/Cat、LayerNorm、Add、MatMul、Mul 和 Softmax 的累计 kernel 时间，以及准备/拷贝事件。

证据：`profiling_metadata.json`、`profiling_analysis.json`、`profile_run.log`、`profile_summary.log`、`profiling/`。

## 与历史模型事实对照

以下数值直接读取历史 `summary.json`/`cpu.json`/`npu.json`。各轮配置均为 native Laya、BF16 autocast、Eager、`fast=False`、`compile=False`、MHA Fast Path 关闭、CPU 4 threads、`npu:0`、10+100；不同轮次 HBM 背景、进程负载和缓存状态可能不同，不将差异归因于训练方法。

| 模型 | CPU E2E mean (ms) | NPU E2E mean (ms) | CPU Forward mean (ms) | NPU Forward mean (ms) | 自身 E2E speedup |
|---|---:|---:|---:|---:|---:|
| **CE-200k（本轮）** | **9695.057** | **37.539** | **9678.093** | **35.988** | **258.269×** |
| SFT-200k（历史） | 9777.273 | 37.569 | 9759.438 | 36.060 | 260.246× |
| RLCD-200k（历史） | 9266.181 | 34.513 | 9249.369 | 33.127 | 268.483× |
| RLCD-50k（历史） | 9859.920 | 34.390 | 9841.604 | 33.048 | 286.707× |
| SFT-50k（历史） | 9549.163 | 34.426 | 9530.503 | 33.031 | 277.381× |


只有模型规模和协议相同的这些 native Laya 结果才列入表中；表格是事实对照，不代表跨轮次严格受控实验。

## AscendBridge 阶段与复现命令

适配目录：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_ce_200k/`。最终规范检查返回 `[check] ✅ adaptations/sharp_421m_ce_200k`。`get_model_info.py` 的远端默认请求在本机出现等待，本轮使用同一 revision 的 `HfApi(endpoint=https://hf-mirror.com)` 取得并保存 discovery 元数据；不影响本地权重、smoke、benchmark 或 profiling 证据。

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
export PYTHONPATH=$PWD/src/laya
export HF_ENDPOINT=https://hf-mirror.com
PY=$PWD/.venvs/sharp-laya-npu/bin/python
AD=/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_ce_200k
B=models/sharp-421m-ce-200k/adaptation/benchmark

$PY $AD/demo.py --dry-run --device npu:0
$PY $AD/demo.py --smoke-test --device cpu
$PY $AD/demo.py --smoke-test --device npu:0
$PY $B/correctness.py --device cpu --output $B/correctness_cpu.json
$PY $B/correctness.py --device npu:0 --output $B/correctness_npu.json
$PY $B/benchmark.py --device cpu --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/cpu.json --progress $B/cpu_progress.json
$PY $B/benchmark.py --device npu:0 --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/npu.json --progress $B/npu_progress.json
$PY $B/profile_npu.py --output $B/profiling_metadata.json --profile-dir $B/profiling
$PY $B/profile_summary.py $B/profiling $B/profiling_analysis.json
$PY /home/naie/.local/share/ascendbridge/repo/adaptation/scripts/check_adaptation.py --adapt sharp_421m_ce_200k
```

## 产物与限制

- 主要报告：`models/sharp-421m-ce-200k/adaptation/benchmark/benchmark_report.md`。
- 身份/环境/资源：`model_manifest.json`、`model_load_validation.json`、`environment.json`、`resource_start.txt`、`resource_end.txt`。
- 正确性：`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`、`temperature_check.json`。
- Benchmark：`cpu.json`、`npu.json`、`summary.json`、progress 文件与日志。
- Profiling：`profiling/`、`profiling_metadata.json`、`profiling_analysis.json`、profile 日志。
- AscendBridge：`ascendbridge_discovery.json`、discovery 日志、适配目录 `demo.py`/smoke 日志/`output.txt`/`.status.json`。
- 本轮只定位瓶颈；未执行 CPU Fast Path、FP32 对照、图编译、量化、性能优化、训练或自动调优。
