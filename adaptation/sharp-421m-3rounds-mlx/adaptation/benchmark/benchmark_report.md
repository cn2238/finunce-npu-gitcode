# SHARP-421M-3rounds-MLX AscendBridge 适配、CPU/NPU Benchmark 与 L1 Profiling

测试日期：2026-10-30 UTC  
模型：`ya9919/sharp-421m-3rounds-mlx`  
固定 revision：`39ab3086ddf9069bc0cc1e06c767bb9cfa18870f`  
产物目录：`models/sharp-421m-3rounds-mlx/adaptation/benchmark/`

## 结论

本轮完成 MLX checkpoint 下载、参数名转换、AscendBridge dry-run、CPU/NPU smoke、正确性验证、CPU/NPU Benchmark 和独立 L1 Profiling。原始 MLX 权重保持不变；Ascend 上执行的是转换后的原生 PyTorch Laya Agent。转换只做容器键名映射，206 个张量与 native `sharp-421m-3rounds` 权重逐元素一致，转换前后最大绝对差为 0，严格加载 missing/unexpected 均为 0。

在固定 `example_request.json`、BF16 autocast、Eager、10 次 warmup + 100 次 formal 条件下，CPU E2E 平均延迟为 **10262.244 ms**，NPU 为 **35.442 ms**，E2E 加速比为 **289.549×**；纯 forward 加速比为 **300.504×**。CPU/NPU 各 100 次均成功，结果 finite 且每台设备内部 hash 稳定。5 个正确性请求 choice 一致率为 **5/5**，最大 probability 绝对误差为 **0.0044**；没有模型级阈值，因此数值验收保持未判定。

## 模型身份与转换

| 项目 | 真实值 |
|---|---|
| Hugging Face 模型 | `ya9919/sharp-421m-3rounds-mlx` |
| revision | `39ab3086ddf9069bc0cc1e06c767bb9cfa18870f` |
| 原始权重 SHA-256 | `c1ec4644c3ad6bf938a6ce88d05113045592bc911b03f28ff4e98b50650f5c0f` |
| 转换权重 SHA-256 | `af285e056a9b604fe806ce764eed9cdb721da63bd46166ce260374762f892cb5` |
| 张量/参数元素 | `206 / 421,293,830` |
| MLX 存储 dtype | `torch.float16` |
| Laya 加载 dtype | `torch.float32` |
| 映射最大绝对差 | `0.0` |
| native 3-rounds 对齐 | `通过，max diff=0` |
| 参数加载 | `passed (Agent construction and key sets complete)` |
| MLX runtime | 未使用；Ascend 执行转换后的 PyTorch checkpoint |

`mlx_config.json` 保留 `dtype=float16`；`rl_agent_config.json` 的 `max_len`、`head_max_len`、temperature 等未被其他 checkpoint 覆盖。温度检查没有 warning，原始及有效 temperature 均保留在 `temperature_check.json`。

## 环境与方法

| 项目 | 实际值 |
|---|---|
| Python | `/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python` |
| PyTorch / torch_npu | `2.12.0+cpu` / `2.12.0` |
| CANN | 9.1.0 |
| NPU | `Ascend910_9382`，可见设备数 `16` |
| CPU 线程 | 4 |
| 精度 | BF16 autocast；参数存储/加载为 FP32 |
| 模式 | Eager，`fast=False`，`compile=False` |
| Transformer MHA Fast Path | 关闭 |
| 请求 | `example_request.json`，SHA-256 `3bb1451ad33e4039fb907c9bd6f0d6be21b46c4f2ef20669771f1367c127a42f` |
| NPU 计时 | 每轮前后 `torch.npu.synchronize()` |

模型加载与 formal 推理分开计时；每轮拆分 preprocess、纯 forward、postprocess 和未归属时间。Benchmark 与 Profiling 为独立进程。运行期间没有终止其他用户或系统进程。AscendBridge 对上游 Hugging Face 的默认 discovery 因外网连接超时，已使用同一 revision 的 `hf-mirror.com` API 保存实际 discovery 数据；dry-run/smoke 和最终规范检查均在本机完成。

## CPU/NPU Benchmark

所有延迟为 100 次 formal 样本统计，单位 ms；吞吐为成功请求数 / E2E 总时间。

| 指标 | CPU | NPU `npu:0` | CPU/NPU |
|---|---:|---:|---:|
| Model loading time | 15173.883 | 4383.444 | — |
| E2E mean | 10262.244 | 35.442 | **289.549×** |
| E2E std | 448.764 | 3.370 | — |
| E2E P50 / P95 | 10395.363 / 10920.166 | 33.283 / 40.006 | — |
| E2E min / max | 9418.571 / 11153.736 | 32.436 / 50.170 | — |
| Forward mean | 10258.597 | 34.138 | **300.504×** |
| Forward std | 448.632 | 3.212 | — |
| Forward P50 / P95 | 10391.600 / 10917.285 | 32.049 / 38.360 | — |
| Preprocess mean | 2.672 | 0.857 | — |
| Postprocess mean | 0.965 | 0.367 | — |
| Unattributed mean | 0.010 | 0.080 | — |
| Throughput (req/s) | 0.097445 | 28.215025 | **289.549×** |
| Formal success | 100/100 | 100/100 | — |
| Outputs finite / stable | True / True | True / True | — |

### 正确性

| 请求 | CPU choice | NPU choice | 一致 | 最大 probability 差 |
|---:|---|---|---|---:|
| 0 | `1` | `1` | 是 | 0.0044 |
| 1 | `C` | `C` | 是 | 0.0034 |
| 2 | `1` | `1` | 是 | 0.0022 |
| 3 | `1` | `1` | 是 | 0.0004 |
| 4 | `1` | `1` | 是 | 0.0033 |

CPU/NPU 输出 finite：`True` / `True`。正式请求 choice 序列均为 `1`。输出 hash 已逐轮保存在 `cpu.json`、`npu.json`；跨设备 hash 不要求相同，因为 BF16 NPU/CPU 数值路径会产生小概率差异。

## 资源与负载证据

正式 NPU Benchmark 的 runtime HBM 快照：

| 时点 | 已用 MiB | 可用 MiB | 总 MiB |
|---|---:|---:|---:|
| Benchmark start | 57469.6 | 5270.4 | 62740.0 |
| Benchmark end | 60195.9 | 2544.1 | 62740.0 |

`npu-smi` 原文、进程和磁盘快照保存在 `resource_start.json`、`resource_end.json`、`resource_start.txt`、`resource_end.txt` 及 `npu.json`。Profiling 原始目录大小约 **15.48 MiB**；`environment.json` 记录了最终 16 个可见设备和整机资源。采集期间调度器在其他 NPU 上有进程运行，本轮没有终止它们，因此跨模型延迟只作事实参考。

## 独立 L1 Profiling

配置：CPU + NPU activities，L1，3 次手动 warmup + 1 次 active，`record_shapes=True`，`profile_memory=False`，active 请求前后同步。Profile 的 active wall time 为 **107.381 ms**，正式 Benchmark 使用独立计时，未把 `prof.step()` 或导出开销混入。

| Profiling 项目 | 真实值 |
|---|---:|
| Step Stage | 103.141 ms |
| Computing | 19.018 ms |
| Preparing | 5.352 ms |
| Communication | 0.000 ms |
| Kernel rows | 2175 |
| API calls | 7586 |
| Trace events | 38525 |
| H2D / D2H | 3 / 0 |

Top device operators（CSV/AscendBridge）：
- `Transpose`：5.0011 ms，291 次
- `Cast`：3.7015 ms，492 次
- `Mul`：1.8074 ms，281 次
- `MatMulV2`：1.2045 ms，128 次
- `Add`：1.0431 ms，145 次
- `LayerNormV3`：1.0367 ms，62 次
- `SoftmaxV2`：0.8652 ms，30 次
- `SelectV2`：0.6507 ms，28 次

Top kernel 聚合：
- `aclnnInplaceCopy_CastAiCore_Cast`：3653.96 μs，468 次
- `aclnnCat_TransposeAiCore_Transpose`：1567.44 μs，112 次
- `aclnnInplaceCopy_TransposeAiCore_Transpose`：1281.02 μs，58 次
- `aclnnMatmul_MatMulCommon_MatMulV2`：1053.06 μs，112 次
- `aclnnMul_MulAiCore_Mul`：1044.86 μs，141 次
- `aclnnAdd_AddAiCore_Add`：1043.08 μs，145 次
- `aclnnLayerNormWithImplMode_LayerNormV3WithImplMode_LayerNormV3`：1036.70 μs，62 次
- `aclnnNeg_TransposeAiCore_Transpose`：1021.48 μs，56 次

API 中 `launch` 次数为 2175，累计 17.3688 ms；`aclrtLaunchKernelWithHostArgs` 也有大量调用，说明单次请求包含大量小 kernel，Host dispatch/launch 是主要开销来源之一。算子热点集中在 Cast、Transpose、MatMulV2、Mul、Add、LayerNormV3、SoftmaxV2。CSV task 统计含 AI vector/core、MIX 和少量 MEMCPY_ASYNC；通信时间为 0，H2D 为 3、D2H 为 0。

Trace 分析结果为 `fallback_ops=[]`、`suspected_fallback_ops=[]`、`fallback_confidence=none`、`has_fallback=false`。CPU 侧 `linear`、`matmul`、`layernorm` 等是前端 dispatch/记录事件；当前 trace 没有把它们关联为已确认 fallback，不能据此证明所有输入形状均无 fallback。`analysis.db` 仅发现 `StepTraceTime` 表，算子时间以 CSV 和 trace 为准。

## 历史模型对照

| 模型 | 本轮/历史精度 | CPU E2E mean | NPU E2E mean | CPU/NPU | 统计口径 |
|---|---|---:|---:|---:|---|
| **SHARP-421M-3rounds-MLX（本轮）** | BF16 autocast | **10262.244** | **35.442** | **289.549×** | 10 warmup + 100 formal |
| SHARP-421M-3rounds native | BF16 autocast | 10565.388 | 39.959 | 264.408× | 10 + 100 |
| SHARP-421M-MLX（此前） | FP32 runtime | 9639.041 | 27.793 | 346.814× | 10 + 100 |
| SHARP-421M native 六轮 | FP32 | 9370.36 | 29.27 | 320.17× | 历史报告 |

本轮 MLX 3-rounds 与 native 3-rounds 权重逐元素一致，配置和请求也保持同一组 3-rounds 语义；但两次运行时间、HBM/其他 NPU 负载和进程状态不同，因此只报告观测值，不把延迟差异归因于 MLX 格式或转换。此前 `sharp-421m-mlx` 使用 FP32 runtime，本轮使用 BF16 autocast，不能直接计算精度变化带来的性能结论。六轮 native 结果同样只作历史参考。CPU Fast Path、本轮 FP32 对照和任何优化路径均未执行。

## 复现命令与产物

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
PY=.venvs/sharp-laya-npu/bin/python
B=models/sharp-421m-3rounds-mlx/adaptation/benchmark
$PY models/sharp-421m-3rounds-mlx/adaptation/convert_mlx_checkpoint.py
$PY models/sharp-421m-3rounds-mlx/adaptation/validate_conversion.py --output models/sharp-421m-3rounds-mlx/adaptation/validation.json
$PY $B/benchmark.py --device cpu --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/cpu.json
$PY $B/benchmark.py --device npu:0 --precision bf16 --warmup 10 --repeats 100 --cpu-threads 4 --output $B/npu.json
$PY $B/profile_npu.py --warmup 3 --output-dir $B/profiling
PROFILE=$(find $B/profiling/l1_profile -type d -name ASCEND_PROFILER_OUTPUT | head -1)
$PY /home/naie/.local/share/ascendbridge/repo/benchmark/scripts/benchmark_tool.py profiling "$PROFILE" --deep -j > $B/profiling_analysis.json
```

主要产物：`model_manifest.json`、`validation.json`、`conversion_manifest.json`、`correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`、`cpu.json`、`npu.json`、逐次日志、`profiling/` 原始 CSV/SQLite/Trace、`profiling_analysis.json`、`trace_analysis.json`、`profiling_manual_summary.json`、`summary.json` 和本报告。

本轮只做适配、正确性、性能基线和 Profiling；没有训练、量化、算子替换、图编译、融合或自动调优。
