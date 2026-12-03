# SHARP-421M-MLX 昇腾 NPU 适配与正确性验证报告

- 验证日期：2026-10-27 UTC
- 模型：`ya9919/sharp-421m-mlx`
- 模型目录：`/home/naie/work/slai/user-fenfenhzong/finance_npu/models/sharp-421m-mlx`
- 适配范围：Ascend NPU 部署与单样例正确性验证
- 本阶段未执行 Benchmark、Profiling 或性能优化

## 结论

SHARP-421M-MLX 已完成 Ascend NPU Eager 适配。MLX 原始权重不能直接被原生 Laya/PyTorch `Agent` 严格加载，原因是模块容器命名不同；已通过显式参数名映射生成独立的 PyTorch checkpoint。原始 MLX 权重未被覆盖，也没有使用原生 `sharp-421m` 权重作为推理输入。

真实 CPU 和 `npu:0` 前向均成功，模型参数设备分别为 `cpu` 和 `npu:0`。同一个 `example_request.json` 的离散选择均为 `3`。CPU/NPU 概率最大绝对差为 `0.0001`；转换后的 MLX 权重与原生 SHARP-421M 的同输入结果逐项一致。该结论覆盖固定单样例，不等同于完整数据集精度评估。

## 模型检查

| 项目 | 实际值 |
|---|---|
| 格式声明 | `laya-mlx`, format version `1` |
| 原始权重精度 | FP16 |
| 权重大小 | 842,609,215 bytes |
| 原始权重 SHA-256 | `2f4f14cfa676fee5c10ddd5207df8b97de3e2dfb1789d61c9c204e68d35bf027` |
| 张量数 | 206 |
| Encoder | ModernBERT, 28 层，hidden size 1024，16 heads |
| 词表 | 50,368 |
| Tokenizer | `tokenizer/tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json` |
| Laya-MLX 入口 | `predict_example.py`, `laya_mlx.agent.Agent` |
| MLX 依赖 | `laya-mlx` commit `9f00d592fcf843753e6d3edd2eab63ec2b44f3c9`，`mlx>=0.32.2,<0.33` |

MLX 推理入口读取 `example_request.json`，创建 `laya_mlx.agent.Agent(dtype="float16", compile=False)`。Ascend 不直接支持 MLX，因此 NPU 路径采用现有 Laya PyTorch Agent，并只对 checkpoint 的模块键名做迁移。

## 权重迁移

原始 MLX 权重和原生 PyTorch 权重均包含 206 个张量。迁移规则如下：

| MLX 键名 | PyTorch Laya 键名 |
|---|---|
| `act_head.layers.0.*` | `act_head.0.*` |
| `act_head.layers.2.*` | `act_head.2.*` |
| `scorer.layers.*` | `scorer.*` |
| `*.self_attn.in_proj.weight` | `*.self_attn.in_proj_weight` |
| `*.self_attn.in_proj.bias` | `*.self_attn.in_proj_bias` |

迁移脚本为 `adaptation/convert_mlx_checkpoint.py`。它保持每个张量的 FP16 dtype 和数值，不做转置、量化、数值重写或算子替换；转换文件仅写入 `adaptation/converted_checkpoint/`。转换文件带有来源 SHA-256 元数据，当前 SHA-256 为 `ff641b4ee145f8b31b26dd7e7ef9fcc86b71e3ed9a37840847747876783133e4`。独立比较结果显示：206 个映射张量的形状和元素值全部一致，`mapped_tensor_mismatch_count=0`。

运行时 Laya 会把 checkpoint 参数加载到 FP32 模型计算，因此本次口径是“FP16 权重来源，FP32 Eager 计算”。

## CPU/NPU 验证

使用文件：`models/sharp-421m-mlx/example_request.json`。每个进程只加载一个 Agent；`fast=False`、`compile=False`；运行前显式关闭 `torch.backends.mha` Fast Path；NPU 前向前后调用 `torch.npu.synchronize()`。

| 配置 | 加载时间 | 单次前向时间 | 参数设备 | 参数 dtype | 结果 |
|---|---:|---:|---|---|---|
| CPU | 4819.02 ms | 2981.19 ms | `cpu` | `torch.float32` | PASS |
| Ascend NPU | 4610.07 ms | 372.43 ms | `npu:0` | `torch.float32` | PASS |

输出：

| 配置 | Choice | P(1) | P(2) | P(3) | Confidence |
|---|---:|---:|---:|---:|---:|
| MLX 转换产物，CPU | 3 | 0.2513 | 0.3389 | 0.4097 | 0.0175 |
| MLX 转换产物，NPU | 3 | 0.2512 | 0.3389 | 0.4098 | 0.0176 |
| 原生 SHARP-421M，CPU | 3 | 0.2513 | 0.3389 | 0.4097 | 0.0175 |
| 原生 SHARP-421M，NPU | 3 | 0.2512 | 0.3389 | 0.4098 | 0.0176 |

比较结果：

- MLX 转换产物 CPU vs 原生 CPU：choice 相同，概率和 confidence 差值均为 0。
- MLX 转换产物 NPU vs 原生 NPU：choice 相同，概率和 confidence 差值均为 0。
- MLX 转换产物 CPU vs NPU：最大概率绝对差 `0.0001`，choice 相同。
- 输出无 NaN/Inf；usage 字段一致，输入 token 数为 81。

## AscendBridge 验证

已在 `/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_mlx` 建立标准 adaptation 入口，指向本项目的转换 checkpoint，不修改既有 `sharp_421m`/`sharp_322m` 产物。

- `demo.py --dry-run`：检测到 `npu:0`，通过。
- `demo.py --smoke-test`：真实加载转换权重并完成 NPU 前向，通过。
- `adaptation/scripts/check_adaptation.py --adapt sharp_421m_mlx`：通过。
- smoke test 记录的参数设备为 `['npu:0']`，Fast Path 和 compile 均关闭。

尝试为该标准 adaptation 执行隔离 `uv sync --extra ascend` 时，uv 解析到了与当前已验证环境不同的 Torch 2.14/CUDA 依赖，并在下载临时包阶段因根 overlay 磁盘空间不足失败。该失败发生在隔离环境安装阶段，没有修改现有 `.venvs/sharp-laya-npu`、CANN、模型原始权重或已完成的验证结果。本次真实验证使用已有环境：Python 3.12.13、PyTorch 2.12.0+cpu、torch_npu 2.12.0、Transformers 4.57.6、CANN 9.1.0、Laya 0.4.2。

## NPU 资源状态与限制

验证期间 `npu-smi` 没有发现运行中的 NPU 进程；因此没有停止系统服务或其他用户进程。8 个 NPU 健康状态均为 `OK`。16 个 Chip 的 HBM 仍有约 59–60 GiB / 65,536 MiB 常驻占用，属于机器基线状态；本次单样例模型加载和推理未发生 OOM。快照保存在 `adaptation/npu_smi_snapshot.txt`。

高 HBM 常驻占用会压缩可用余量，可能影响更长序列、批量、并发或后续 profiling；本次只验证了单请求，不能据此推断高负载场景稳定性。

## 可复现命令

```bash
cd /home/naie/work/slai/user-fenfenhzong/finance_npu
PYTHON=.venvs/sharp-laya-npu/bin/python

# 从 MLX 原始权重生成独立的 PyTorch 键名映射 checkpoint
$PYTHON models/sharp-421m-mlx/adaptation/convert_mlx_checkpoint.py --force

# CPU 单样例
$PYTHON models/sharp-421m-mlx/adaptation/predict_npu.py \
  --device cpu \
  --output models/sharp-421m-mlx/adaptation/cpu_result.json

# Ascend NPU 单样例
$PYTHON models/sharp-421m-mlx/adaptation/predict_npu.py \
  --device npu:0 \
  --output models/sharp-421m-mlx/adaptation/npu_result.json

# 比较转换产物与原生 SHARP-421M、CPU/NPU 输出
$PYTHON models/sharp-421m-mlx/adaptation/compare_results.py
```

## 产物

- `adaptation/convert_mlx_checkpoint.py`：MLX → PyTorch 键名迁移脚本
- `adaptation/predict_npu.py`：CPU/NPU 真实推理脚本
- `adaptation/compare_results.py`：权重和输出比较脚本
- `adaptation/converted_checkpoint/`：独立转换 checkpoint
- `adaptation/conversion_manifest.json`：来源、SHA-256、映射和 dtype 记录
- `adaptation/model_analysis.json`：模型结构、Tokenizer、MLX 路径分析
- `adaptation/validation_summary.json`：逐元素权重比较和输出比较
- `adaptation/cpu_result.json`、`npu_result.json`：本次真实结果
- `adaptation/native_cpu_result.json`、`native_npu_result.json`：原生 421M 同输入参考结果
- `adaptation/npu_smi_snapshot.txt`：NPU 健康和负载快照
