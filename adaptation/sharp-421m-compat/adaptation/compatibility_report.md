# `ya9919/sharp-421m-compat` Ascend NPU 兼容性验证

验证日期：2026-10-30 UTC。项目目录：`/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`。

## 结论

`ya9919/sharp-421m-compat` 可以复用已完成的 `sharp-421m` AscendBridge/Laya Eager 适配实现。两个仓库的 `model.safetensors` 字节级完全相同，206 个张量的名称、形状和 dtype 完全一致，421,293,830 个参数逐元素最大绝对差为 `0.0`。`encoder/config.json`、输入样例和依赖也完全相同。

唯一配置差异是 `rl_agent_config.json` 的元数据字段：`model_name` 从 `fin-laya-6-rounds` 改为 `fin-laya`。该字段不参与网络结构构造或前向计算，因此判定为 `compatible_metadata_only`，无需重新做 10 warmup + 100 formal Benchmark 或独立 Profiling。

## 下载与完整性

- 固定 revision：`efeafff28ec6c9ece32b995cfee8ba1522ad5622`。
- 下载源：`https://hf-mirror.com`；完整快照包含 20 个文件。
- `model.safetensors`：842,609,220 bytes，SHA-256 `5b8cda43c63beaccf014e12845f6205d74e78695abfe60839ef41491b2fdebe9`。
- 所有快照文件的大小和 SHA-256：`download_manifest.json`。

## 与 SHARP-421M 的逐项比较

| 项目 | 结果 |
|---|---|
| `encoder/config.json` | 字节级相同 |
| 权重键 | 206 / 206，相同 |
| 张量形状和 dtype | 完全相同 |
| 参数元素数 | 421,293,830 / 421,293,830 |
| 权重逐元素差异 | max abs `0.0`，不同元素 `0` |
| `example_request.json` | 字节级相同 |
| `requirements.txt` | 字节级相同 |
| `rl_agent_config.json` | 仅 `model_name` 不同 |

完整机器可读证据见 `compatibility_check.json` 和 `compatibility_check.log`。

## AscendBridge 验证

适配入口：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_compat`。

- Discovery：固定 revision 的 Hugging Face API/快照记录了 20 个文件。
- Dry-run：`demo.py --dry-run` 检测到 `npu:0`，`npu_detected=true`。
- 配置：PyTorch Laya，Eager，`fast=False`，`compile=False`，MHA Fast Path 关闭，BF16 autocast，模型参数 dtype 为 FP32。
- CPU smoke：通过，输出 choice `3`，无 NaN/Inf。
- NPU smoke：通过，所有参数位于 `npu:0`，输出 choice `3`，无 NaN/Inf。
- AscendBridge 本地规范检查：`check_adaptation.py --adapt sharp_421m_compat` 返回 PASS。

直接 smoke 原始日志：`smoke_cpu.log`、`smoke_npu.log`；适配状态：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_compat/.status.json`。

AscendBridge 的隔离环境验证曾实际尝试，但 `uv sync --extra ascend` 在 10 GiB overlay 中下载可选 CUDA/Triton 依赖时因 `No space left on device` 失败；这不是模型或 NPU 前向失败。失败日志保存在该 adaptation 的 `environment_validation.log`，失败现场已清理以恢复磁盘空间；现有 `.venvs/sharp-laya-npu` 的直接 smoke 已通过。

## 五请求 CPU/NPU 正确性

使用相同 Agent 参数和 5 个请求，NPU 每次前后执行 `torch.npu.synchronize()`：

| 指标 | 结果 |
|---|---:|
| choice 一致 | 5/5 |
| 最大概率绝对差 | 0.0043 |
| CPU 全部 finite | true |
| NPU 全部 finite | true |
| CPU 加载时间 | 3136.37 ms |
| NPU 加载时间 | 3240.21 ms |

逐请求 choice、概率、耗时和输出哈希见 `correctness_cpu.json`、`correctness_npu.json`、`correctness_comparison.json`。本次 5 请求是兼容性验证，不是性能基准；没有将其计入原有 100 次统计。

## Benchmark 复用说明

由于权重、结构、输入和运行配置与已完成 SHARP-421M 适配一致，按提示词要求不重复有效测试。可复用的 SHARP-421M 基准结果来自 `models/sharp-421m/reports/benchmark_20261027.md`：

| 配置 | 加载 | Mean Latency | P50 | P95 | Throughput |
|---|---:|---:|---:|---:|---:|
| CPU Fast Path 关闭 | 5450.74 ms | 9370.36 ms | 9363.25 ms | 9621.46 ms | 0.1067 req/s |
| CPU Fast Path 开启 | 3216.46 ms | 9417.44 ms | 9427.11 ms | 9635.21 ms | 0.1062 req/s |
| NPU `npu:0` Fast Path 关闭 | 5105.40 ms | 29.27 ms | 28.92 ms | 33.44 ms | 34.1680 req/s |

对应 speedup 为 CPU slow path → NPU `320.17x`，CPU fast path → NPU `321.78x`。这些是已完成 `sharp-421m` 的历史结果，本兼容性任务没有重新计时或混合新数据。

## Profiling 与 CPU fallback 证据

未重新采集 Profiling；复用与字节级相同权重/结构对应的有效 L1 结果，复用清单见 `profiling_reuse.json`。原始 Profiling 目录位于 `models/sharp-421m-mlx/adaptation/benchmark/profiling/`，其分析结果包括：

- Step stage `39.2625 ms`，Computing `15.367 ms`。
- Kernel rows `1667`，API calls `5698`。
- 热点包含 Transpose、MatMulV2、Mul、Add、LayerNormV3、SoftmaxV2。
- H2D `3`、D2H `0`。
- `fallback_ops=[]`、`suspected_fallback_ops=[]`、`fallback_confidence=none`、`has_fallback=false`。

该 fallback 结论仅覆盖复用的采样 shape；`fallback_confidence=none` 不等价于对所有输入形状的绝对证明。由于没有新的 Profiling，本报告没有把兼容性验证的 smoke 计时混入 Profiling 数据。

## 资源记录

未终止任何其他用户进程。验证后 `npu-smi` 显示 16 个 Chip 健康状态均为 OK，`npu:0` HBM 约 `60207/65536 MiB`，其余设备也保持高 HBM 常驻；磁盘快照显示项目所在文件系统可用约 `579T`。原始设备和进程记录见 `npu_smi_after.txt`、`process_snapshot.txt`、`disk_snapshot.txt`。

## 可复现命令

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
.venvs/sharp-laya-npu/bin/python models/sharp-421m-compat/adaptation/compatibility_check.py
.venvs/sharp-laya-npu/bin/python models/sharp-421m-compat/adaptation/correctness.py \
  --device cpu --output models/sharp-421m-compat/adaptation/correctness_cpu.json
.venvs/sharp-laya-npu/bin/python models/sharp-421m-compat/adaptation/correctness.py \
  --device npu:0 --output models/sharp-421m-compat/adaptation/correctness_npu.json
python /home/naie/.local/share/ascendbridge/repo/adaptation/scripts/check_adaptation.py \
  --adapt sharp_421m_compat --base-dir adaptations
```

本任务没有下载新权重以外的模型副本，没有修改原始权重，没有训练、量化、图编译、算子替换或性能优化。
