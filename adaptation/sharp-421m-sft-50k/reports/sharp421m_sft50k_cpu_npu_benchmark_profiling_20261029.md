# SHARP-421M SFT-50k CPU/NPU Benchmark 与 Profiling

日期：2026-10-29  
模型：`ya9919/sharp-421m-sft-50k`  
固定 revision：`1e48f26b23b1142b316cc378e0b8254c7de7d341`

## 结论

本轮目标 checkpoint 已独立完成 AscendBridge dry-run、CPU/NPU smoke、正确性验证、CPU/NPU 各 10 次 warmup + 100 次正式请求，以及独立 L1 NPU profiling。CPU 与 NPU 正式请求均为 100/100 成功，输出 finite 且各设备内部重复输出稳定。固定协议下，NPU E2E 平均延迟为 **34.426 ms**，CPU 为 **9549.163 ms**，CPU/NPU E2E 加速比为 **277.381×**；纯 forward 平均加速比为 **288.534×**。

结果来自真实执行，未执行量化、算子替换、图编译、融合或自动调优。

## 去重与模型身份

- 目标目录此前不存在，AscendBridge adaptations 中此前没有 `sharp_421m_sft_50k`；因此本轮新建独立适配。
- `release_metadata.json` 的旧名称为 `ya9919/laya-finance-matched-sft-50k`，其内容与当前仓库的 50k SFT 说明相符；实际下载身份是 `ya9919/sharp-421m-sft-50k`，revision 固定为上面的 commit。
- 50k 权重 SHA-256：`6e83190fba292baf5f2ff0446b63820030a4fc56075d94d66263621e31142d16`。
- 200k 权重 SHA-256：`56f5540188c93c880bbc4b3f041d2a6d756cc1b17551171ec745606ab394bf72`。两者不同，未误用 200k 权重。
- 权重文件 842,609,220 bytes，206 个 tensor，421,293,830 个参数元素，存储 dtype 为 float16；运行时加载参数 dtype 为 float32，CPU/NPU 外层使用 BF16 autocast。
- 50k 配置 `max_len=622`、`head_max_len=212`、2 层原生 decision head；没有复制 200k 的 `max_len=632`。

## 环境与协议

- 项目实际工作路径：`/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`。
- 用户可见同步路径：`/home/naie/work/slai/user-fenfenhzong/finance_npu`；两者实际指向同一工作区。
- Python：3.12.13；PyTorch：2.12.0+cpu；torch_npu：2.12.0；Transformers：4.57.6；CANN：9.1.0；AscendBridge commit：`ef694e148dd64e8eb71855331c3f0445a3929417`。
- 设备：`npu:0`，逻辑设备来自 8 个 NPU、16 个物理 Chip 的机器；参数实际位于 `npu:0`，未使用 offload 或多卡切分。
- Eager，`compile=False`，`fast=False`，Transformer MHA Fast Path 关闭；CPU intra/inter-op threads 均为 4；CPU 与 NPU 均为 BF16 autocast。
- 目标仓库没有 `example_request.json`。本轮使用 `models/sharp-421m/example_request.json` 原样副本，SHA-256 为 `3bb1451ad33e4039fb907c9bd6f0d6be21b46c4f2ef20669771f1367c127a42f`，来源和哈希已记录。

## 正确性与 temperature

使用固定请求、3 个不同文本/候选数量的构造请求，以及一个 11 选项请求。CPU/NPU 均 5/5 成功，choice 序列均为 `1, C, 1, 1, 1`，choice 一致率为 5/5，所有概率和输出均 finite。最大跨设备概率绝对误差为 **0.0163**（11 选项诊断请求）。没有模型级数值阈值，因此记录为“误差已测量，数值验收尚未判定”；没有完整 household state 和真实标签，不报告任务准确率。

目标配置原始 `choice:11+` temperature 为 `0.10058280825614929`。Laya runtime 接受范围为 `[0.5, 5.0]`，实际生效值为 `0.5`，加载时产生 warning。该行为来自未修改的原生 runtime；固定 benchmark 的 3 选项请求不触发该分支，11 选项诊断请求触发。原始与有效值、warning 保存在 `temperature_check.json`。

## CPU/NPU Benchmark

统计只使用 100 次 formal 请求；warmup 不计入。E2E 包含预处理、同步后的完整 forward、后处理和未归属开销。NPU 每次请求前后均 `torch.npu.synchronize()`；模型加载时间单独计时。吞吐是 `100 / formal E2E 总秒数`，表示完整请求吞吐。

| 指标 | CPU | NPU `npu:0` | CPU/NPU |
|---|---:|---:|---:|
| Model loading time (ms) | 3154.093 | 15551.822 | — |
| E2E mean (ms) | 9549.163 | 34.426 | **277.381×** |
| E2E std (ms) | 232.435 | 2.708 | — |
| E2E P50 (ms) | 9518.562 | 34.121 | — |
| E2E P95 (ms) | 9843.390 | 35.787 | — |
| E2E min/max (ms) | 9187.183 / 11320.231 | 33.165 / 59.332 | — |
| Forward mean (ms) | 9530.503 | 33.031 | **288.534×** |
| Forward std (ms) | 233.025 | 2.658 | — |
| Forward P50/P95 (ms) | 9503.332 / 9830.901 | 32.802 / 34.396 | — |
| Preprocess mean (ms) | 3.148 | 0.879 | — |
| Postprocess mean (ms) | 0.595 | 0.106 | — |
| Unattributed mean (ms) | 14.918 | 0.410 | — |
| Throughput (request/s) | 0.104721 | 29.047674 | 277.381× |
| Formal success | 100/100 | 100/100 | — |

每个设备的 100 条逐次记录保存在 `cpu.json` 和 `npu.json`，过程文件保存在 `cpu_progress.json` 与 `npu_progress.json`。CPU/NPU 输出在正式请求中均 finite、内部哈希稳定。

## 资源负载

运行前后均保存 `resource_start.txt`、`environment.json` 和 benchmark JSON 内的 `resource_start/resource_end`。8 个逻辑 NPU 健康状态为 OK；16 个物理 Chip 的 HBM 在约 59–60 GiB/Chip 的高占用背景下运行，未发现 NPU 进程残留或 OOM。`npu:0` runtime 监控约为 60,161.9 MiB used / 62,740 MiB total；正式运行期间 monitor 采样记录在 `npu.json`。项目盘约 580T 可用，profiling 目录约 19 MiB。没有终止其他用户或系统进程。

高 HBM 占用说明：本轮模型仍可加载并完成 100 次请求，HBM 未导致 OOM；它降低了可用余量，可能增加分配压力，因此保留为结果解释的环境条件。

## 独立 NPU Profiling

Profiling 与正式 benchmark 为不同进程，配置为 CPU + NPU activities、L1、3 次 warmup、1 次 active request、`record_shapes=True`、`profile_memory=False`，边界同步。原始目录为 `profiling/`，元数据为 `profiling_metadata.json`，解析为 `profiling_analysis.json`。

真实 L1 证据：

- Step Stage：54,505.5 us；Computing：19,373.36 us；Preparing：2,889.75 us；通信：0；Free：35,132.06 us。
- kernel rows：2,175；不同 kernel 名称：61。
- 主要累计 kernel：Cast 3,725.08 us/468 次；Transpose 1,646.90 us/112 次；LayerNormV3 1,129.74 us/62 次；Transpose copy 1,122.92 us/58 次；Add 1,094.74 us/145 次；MatMulV2 1,050.10 us/112 次；Mul 1,022.98 us/141 次；SoftmaxV2 821.30 us/30 次。
- Trace 共 38,525 events、337 个 timed names；H2D 3、D2H 3；没有名称中含 `fallback` 的事件。无命名 fallback 不能证明没有 CPU staging；`aten::to`、`aten::copy_`、`empty_strided` 等事件表明存在准备/拷贝路径，应结合更细粒度 trace 继续确认。
- `benchmark_tool.py profiling --deep` 对本次 CANN 9.1 输出只识别到 `analysis.db` 的 `StepTraceTime`，提示缺少 `api_statistic.csv` 和 `step_trace_time.csv`；Ascend torch profiler 生成的完整 CSV、SQLite 和 trace 仍保留，结论以 raw CSV/trace 的实际内容为准。

主要瓶颈候选是大量 Cast/Transpose/MatMul/LayerNorm/Softmax kernel 及 host/device 准备开销；本轮只定位，不执行优化。

## 与 SFT-200k 对照

SFT-200k 原始报告和 JSON 产物位于 `models/sharp-421m-sft-200k/adaptation/benchmark/`。两轮均为 ModernBERT-large 421M、原生两层 Laya head、BF16 autocast、Eager、`compile=False`、`fast=False`、MHA Fast Path 关闭、CPU 4 threads、`npu:0`、10+100、相同请求哈希，因此可作协议层事实对照；50k/200k 是训练样本规模，不能据此推断推理计算量。

| 模型 | CPU E2E mean (ms) | NPU E2E mean (ms) | 各自 CPU/NPU E2E speedup |
|---|---:|---:|---:|
| SFT-50k（本轮） | 9549.163 | 34.426 | 277.381× |
| SFT-200k（已完成原始结果） | 9777.273 | 37.569 | 260.246× |

两轮运行时的 HBM 背景、加载时间和进程负载并非完全相同，因此不把 50k/200k 延迟比解释为训练规模造成的因果性能差异；只报告各自原始结果和各自加速比。

## AscendBridge 阶段

适配目录：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_sft_50k/`。`output.txt` 记录 dry-run，`.status.json` 标记 discovery、dry-run、smoke、correctness、benchmark、profiling 均完成；项目侧适配与 benchmark 证据在本目录中保存。

## 复现命令

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
export PYTHONPATH=$PWD/src/laya
PY=$PWD/.venvs/sharp-laya-npu/bin/python
$PY /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_sft_50k/demo.py --dry-run
$PY /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_sft_50k/demo.py --smoke-test --device cpu
$PY /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_sft_50k/demo.py --smoke-test --device npu:0
$PY models/sharp-421m-sft-50k/adaptation/benchmark/correctness.py --device cpu --output models/sharp-421m-sft-50k/adaptation/benchmark/correctness_cpu.json
$PY models/sharp-421m-sft-50k/adaptation/benchmark/correctness.py --device npu:0 --output models/sharp-421m-sft-50k/adaptation/benchmark/correctness_npu.json
$PY models/sharp-421m-sft-50k/adaptation/benchmark/benchmark.py --device cpu --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output models/sharp-421m-sft-50k/adaptation/benchmark/cpu.json --progress models/sharp-421m-sft-50k/adaptation/benchmark/cpu_progress.json
$PY models/sharp-421m-sft-50k/adaptation/benchmark/benchmark.py --device npu:0 --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output models/sharp-421m-sft-50k/adaptation/benchmark/npu.json --progress models/sharp-421m-sft-50k/adaptation/benchmark/npu_progress.json
$PY models/sharp-421m-sft-50k/adaptation/benchmark/profile_npu.py --output models/sharp-421m-sft-50k/adaptation/benchmark/profiling_metadata.json --profile-dir models/sharp-421m-sft-50k/adaptation/benchmark/profiling
$PY models/sharp-421m-sft-50k/adaptation/benchmark/profile_summary.py models/sharp-421m-sft-50k/adaptation/benchmark/profiling models/sharp-421m-sft-50k/adaptation/benchmark/profiling_analysis.json
```

## 产物索引

- 报告：`models/sharp-421m-sft-50k/reports/sharp421m_sft50k_cpu_npu_benchmark_profiling_20261029.md`
- 适配状态：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_sft_50k/.status.json`
- 身份/权重：`adaptation/benchmark/model_manifest.json`、`environment.json`
- 正确性：`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`
- Benchmark：`cpu.json`、`npu.json`、`summary.json`、逐次 progress/log
- Profiling：`profiling/`、`profiling_metadata.json`、`profiling_analysis.json`、`benchmark_tool_profiling.json`
- 温度诊断：`temperature_check.json`

未完成事项：本轮没有执行 CPU 原生 Fast Path 对照，也没有进行任何性能优化；两者均按提示词留作后续独立任务。
