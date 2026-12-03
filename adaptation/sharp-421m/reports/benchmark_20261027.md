# SHARP-421M CPU / Ascend NPU Eager 性能测试报告

- 测试日期：2026-10-27 UTC
- 模型：SHARP-421M
- 模型目录：`models/sharp-421m`
- 权重格式：Safetensors
- 推理框架：PyTorch Laya；NPU 使用 `torch_npu`
- 精度：FP32
- 推理模式：Eager
- 输入：`models/sharp-421m/example_request.json`
- Warmup：10 次
- 正式测试：100 次
- NPU：`npu:0`

## 测试配置

测试复用 Laya 原生 `Agent` 加载路径和 `Agent.predict()`，每个配置在独立进程中只加载一次模型。模型加载时间从创建 Agent 前开始计时，并与推理时间分开记录。

NPU 每次正式推理前后调用 `torch.npu.synchronize()`，避免异步执行造成延迟低估。CPU 测试固定为 4 个 PyTorch 线程。所有配置均使用相同请求和相同模型权重。

测试配置如下：

| 配置 | 设备 | Transformer Fast Path | Compile | 精度 |
|---|---|---:|---:|---:|
| CPU Slow Path | CPU | 关闭 | 关闭 | FP32 |
| CPU Fast Path | CPU | 开启 | 关闭 | FP32 |
| NPU Slow Path | Ascend `npu:0` | 关闭 | 关闭 | FP32 |

## 性能结果

| 配置 | Model Loading Time | Mean Latency | P50 Latency | P95 Latency | Throughput |
|---|---:|---:|---:|---:|---:|
| CPU，Fast Path 关闭 | 5450.74 ms | 9370.36 ms | 9363.25 ms | 9621.46 ms | 0.1067 req/s |
| CPU，Fast Path 开启 | 3216.46 ms | 9417.44 ms | 9427.11 ms | 9635.21 ms | 0.1062 req/s |
| Ascend NPU，Fast Path 关闭 | 5105.40 ms | 29.27 ms | 28.92 ms | 33.44 ms | 34.1680 req/s |

Speedup 按 `CPU Mean Latency / NPU Mean Latency` 计算：

| 对比 | Speedup |
|---|---:|
| CPU Fast Path 关闭 → NPU | **320.17×** |
| CPU Fast Path 开启 → NPU | **321.78×** |

CPU 原生 Fast Path 在本次输入和硬件上没有带来推理收益：关闭时平均延迟为 9370.36 ms，开启时为 9417.44 ms，差异约 0.5%，处于本次测试波动范围内。

## 输出一致性

- CPU Slow Path 100 次输出完全一致。
- CPU Fast Path 100 次输出完全一致。
- NPU Slow Path 100 次输出完全一致。
- CPU 与 NPU 的离散选择均为 `3`。
- CPU 与 NPU 概率最大绝对差为 `0.0001`。

CPU 示例概率为：

```text
1: 0.2513
2: 0.3389
3: 0.4097
```

NPU 示例概率为：

```text
1: 0.2512
2: 0.3389
3: 0.4098
```

## NPU 资源与负载记录

测试前选择 `npu:0`，`npu-smi` 显示该卡无其他运行进程，AICore 利用率为 0%。机器整体 16 个 Chip 的 HBM 占用持续较高，runtime 读取的测试前可用 HBM 约为 5.27 GiB。

模型加载和测试完成后，`npu:0` 的 runtime 内存情况为：

| 项目 | 数值 |
|---|---:|
| 总 HBM | 62740 MiB |
| 已使用 HBM | 59341.53 MiB |
| 可用 HBM | 3398.47 MiB |

测试期间未发生 OOM，Agent 参数设备确认为 `npu:0`，参数 dtype 确认为 `torch.float32`。NPU 正式推理耗时约 2.9 秒，因此后台 `npu-smi` 监控采样数量有限；测试前后快照均记录在原始 JSON 中。

## 结论

在当前机器约 91% HBM 常驻占用的条件下，SHARP-421M 能够稳定完成 FP32 Eager NPU 推理。对本固定请求，NPU 平均单次延迟约 29.27 ms，吞吐约 34.17 req/s，相比 CPU Eager 路径约有 320 倍加速。CPU Fast Path 开关对本模型和输入没有明显改善。

本报告结果适用于当前固定请求、当前软件环境和当前 NPU 资源状态。高 HBM 常驻占用没有阻止测试，但会减少可用余量，后续进行更长输入、批量或并发测试时仍需重新检查内存和设备进程。

## 原始产物

- [汇总 JSON](../../../../verification/20261027/summary.json)
- [CPU Slow Path JSON](../../../../verification/20261027/cpu_slow.json)
- [CPU Fast Path JSON](../../../../verification/20261027/cpu_fast.json)
- [NPU Slow Path JSON](../../../../verification/20261027/npu_slow.json)
- [Benchmark 脚本](../../../../verification/20261027/sharp_benchmark.py)
