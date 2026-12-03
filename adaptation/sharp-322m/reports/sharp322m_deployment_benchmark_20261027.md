# SHARP-322M Ascend NPU 部署与 CPU/NPU 基线报告

测试日期：2026-10-27  
模型：`ya9919/sharp-322m`（SHARP-322M / FinL-bilingual native PyTorch）  
模型目录：`/home/naie/work/slai/user-fenfenhzong/finance_npu/models/sharp-322m`

## 第一部分：部署状态

SHARP-322M 已完整下载并完成原生 PyTorch CPU 推理、Ascend NPU FP32 Eager 推理。NPU 推理使用 `npu:0`，模型参数全部位于 NPU，未发生 CPU fallback，Transformer Fast Path 已关闭，未使用 `torch.compile`、AMP、量化或自定义 Ascend C 算子。

| 项目 | 实际值 |
|---|---|
| 权重 | `model.safetensors`，643,835,524 bytes |
| 文件 | 16 个仓库文件，包含 encoder config、tokenizer、example request、qa_examples |
| 模型配置 | ModernBERT/mmBERT 系列，22 层，hidden size 768，FP32 config |
| Python | 3.12.13 (aarch64) |
| PyTorch | 2.12.0+cpu |
| torch_npu | 2.12.0 |
| Transformers | 4.57.6 |
| CANN | 9.1.0 |
| Laya | 固定上游 commit `68804629e8ccd9d616d48a40e87de9fabbeae069` |
| 推理模式 | PyTorch Eager，FP32 |
| CPU 线程 | 4 个 PyTorch 线程 |
| NPU 参数设备 | `npu:0` |
| NPU 参数 dtype | `torch.float32` |

模型下载采用 `huggingface_hub.snapshot_download`，使用 `https://hf-mirror.com`、可复用本地文件的下载机制；未覆盖 SHARP-421M。模型清单及 SHA-256 记录在 `verification/20261027/sharp322_model_manifest.json`。

## 第二部分：适配过程

本机 AscendBridge 安装目录为 `/home/naie/.local/share/ascendbridge/repo`。本次实际调用了以下能力：

1. `scripts/get_model_info.py ya9919/sharp-322m`：识别为 Custom 模型，列出 16 个仓库文件和模型元数据。
2. `adaptations/sharp_322m/demo.py`：建立独立 adaptation，显式选择 `npu:0`，关闭 MHA Fast Path，加载完整 Agent，并用同步前向验证参数设备和 dtype。
3. `adaptation/scripts/check_adaptation.py --adapt sharp_322m --skip-status`：检查通过。
4. AscendBridge adaptation smoke test：返回 `device_resolved=npu:0`、`parameter_devices=[npu:0]`、`dtype=torch.float32`，推理输出结构正确。

适配代码位于 `/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_322m`，其 `models` 链接复用本项目已下载的 SHARP-322M。基准脚本位于项目 `verification/20261027/sharp322_benchmark.py`。由于这是 Laya 自定义 Agent，不套用标准 Transformers `accuracy_run.py` 模板；基准直接复用已验证的 Laya Agent，并独立记录加载和前向时间。

CPU 与 NPU 使用完全相同的 `example_request.json`。CPU 和 NPU 单样例均选择 `A`，`confidence=0.0068`、`answer_confidence=0.388`；概率最大绝对差为 `0.0001`（四位小数输出的量化差异），结构化字段一致。100 次重复测试中每个配置的输出均完全一致。

## 第三部分：CPU/NPU 性能测试

协议：模型在每个独立进程中只加载一次；加载时间单独计时；10 次 warmup；100 次正式推理；NPU 每次推理前后执行 `torch.npu.synchronize()`；测试期间采集 `npu-smi` 和 `torch.npu.mem_get_info()`。

| 配置 | 加载时间 (ms) | Mean (ms) | P50 (ms) | P95 (ms) | Min (ms) | Max (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU Slow Path（Fast Path 关闭） | 3917.67 | 7645.03 | 7643.02 | 7806.12 | 7447.68 | 8001.49 | 0.1308 |
| CPU Fast Path（补充） | 5746.92 | 7759.84 | 7739.64 | 7977.69 | 7502.50 | 8832.41 | 0.1289 |
| Ascend NPU Slow Path（Fast Path 关闭） | 5073.59 | 23.19 | 22.96 | 25.04 | 21.68 | 27.86 | 43.1156 |

相对加速比按正式 100 次推理的平均延迟计算：

- CPU Slow / NPU：**329.62×**
- CPU Fast / NPU：**334.57×**
- CPU Fast Path 比 CPU Slow Path 平均慢约 **1.50%**，因此本机 CPU 默认 Fast Path 没有带来收益。

NPU 资源记录：测试开始和结束时 `npu-smi` 均显示 `npu:0` 无运行进程；测试结束 runtime 统计为总 HBM 62,740 MiB、已用 58,827.85 MiB、可用 3,912.15 MiB。16 个 Chip 的常驻 HBM 占用持续存在，但本轮没有 OOM 或运行时错误。原始 `npu-smi` 和逐次延迟数据保存在 `verification/20261027/sharp322_npu_slow.json`，结束快照保存在 `verification/20261027/npu_smi_after_sharp322.txt`。

固定输入重复 100 次主要测量执行延迟和稳定性，不构成 100 道独立题目的准确率评估；仓库提供的 `qa_examples.json` 明确缺少完整 household state，因此没有把它们冒充完整业务准确率数据集。

## 第四部分：与 SHARP-421M 对比

两次测试均为本机 FP32、PyTorch Eager、10 次 warmup、100 次正式推理、相同的单请求计时口径；但两个模型的 Encoder、Tokenizer 和 example request 不同，以下只能作为本机部署基线参考，不能单独归因于参数量。

| 模型 | CPU Slow Mean (ms) | CPU Fast Mean (ms) | NPU Mean (ms) | NPU P95 (ms) | CPU Slow/NPU |
|---|---:|---:|---:|---:|---:|
| SHARP-421M | 9370.36 | 9417.44 | 29.27 | 33.44 | 320.17× |
| SHARP-322M | 7645.03 | 7759.84 | 23.19 | 25.04 | 329.62× |

在本机固定样例下，SHARP-322M 的 NPU 平均延迟比 421M 低约 20.77%，CPU Slow 平均延迟低约 18.41%。官方 A100 FP16/MLX FP16 数据与本次 Ascend FP32 Eager 不属于同一硬件、精度、输入和计时条件，未作为验收目标。

## 第五部分：遗留问题

- **功能问题：** 未发现。CPU 和 NPU 完整请求均成功返回结构化决策。
- **数值一致性：** choice、confidence 和 answer confidence 一致；概率最大绝对差 0.0001，受结果四位小数显示限制。若需要更严格的 logits 级比较，需要 Laya Agent 暴露未四舍五入的 head logits。
- **性能问题：** CPU Fast Path 在本机略慢于关闭路径；本次按要求不进入优化阶段。NPU 已是纯 Eager FP32 路径。
- **资源问题：** 16 个 Chip 的 HBM 常驻占用较高，测试结束 `npu:0` 可用 HBM 约 3.91 GiB；本轮未 OOM。运行前检查到 NPU 无运行进程，没有停止其他用户或系统服务进程。
- **评测覆盖：** 当前是相同固定请求的稳定性/延迟基线，不是完整独立题目准确率评估。

## 产物索引

- 模型：`models/sharp-322m/`
- SHARP-322M 专属基准目录：`models/sharp-322m/benchmark/`
- SHARP-322M 专属适配说明：`models/sharp-322m/adaptation/`
- CPU 推理输出：`verification/20261027/sharp322_cpu_result.json`
- NPU 推理输出：`verification/20261027/sharp322_npu_result.json`
- CPU Slow 原始结果：`verification/20261027/sharp322_cpu_slow.json`
- CPU Fast 原始结果：`verification/20261027/sharp322_cpu_fast.json`
- NPU Slow 原始结果：`verification/20261027/sharp322_npu_slow.json`
- 汇总：`verification/20261027/sharp322_summary.json`
- 基准脚本：`verification/20261027/sharp322_benchmark.py`
- AscendBridge adaptation：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_322m/`
