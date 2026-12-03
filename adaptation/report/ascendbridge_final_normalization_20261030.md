# finance_npu AscendBridge 最终规范化检查报告

检查日期：2026-10-30 UTC；Collection：ya9919/s-mas-models-sharp；模型数：17。

本轮只补标准 entry、执行 dry-run/CPU/NPU smoke/check 并汇总已有证据；没有重复有效 Benchmark/Profiling，没有修改原始权重，也没有终止其他进程。

## 结论

- sharp-421m 已补建标准 entry，并通过 dry-run、CPU smoke、NPU smoke 与 check_adaptation。
- sharp-4b 已增加标准 sanitized alias sharp_4b，canonical 实现仍为 sharp_4b_lora_200k，身份与 LoRA/底座加载路径一致。
- sharp-421m-compat 保留兼容性结果；隔离 uv gate 因 overlay 磁盘不足失败，直接模型 smoke 通过，未归类为推理失败。

## 统一清单

| 模型 | 参数规模 | 权重格式 | entry/状态 | 配置（精度；预热+正式；NPU） | CPU E2E ms | NPU E2E ms | E2E 加速比 | Forward CPU/NPU ms | 吞吐 CPU/NPU req/s | 正确性 | Profiling/fallback | 证据 |
|---|---|---|---|---|---:|---:|---:|---|---|---|---|---|
| ya9919/sharp-421m-mlx | ~421M | safetensors; FP16 storage, FP32 runtime; MLX source converted to PyTorch | sharp_421m_mlx/completed | FP32 runtime compute from FP16 MLX source; 10+100; npu:0 | 9639.04 | 27.79 | 346.81x | 9635.25/26.67 (361.31x) | 0.10/35.98 | 1/1, finite=True | passed / none / not confirmed | B:independent measured; P:independent measured |
| ya9919/sharp-322m | ~322M | safetensors; FP16 storage, FP32 runtime | sharp_322m/completed | FP32; 10+100; npu:0 | 7645.03 | 23.19 | 329.62x | —/— (—x) | 0.13/43.12 | 1/1, finite=True | passed (historical report) / none / not confirmed | B:independent measured; P:historical reuse |
| ya9919/sharp-322m-mlx | ~322M | safetensors; FP16 storage, FP32 runtime; MLX source converted to PyTorch | sharp_322m_mlx/completed | FP32 runtime compute from FP16 MLX source; 10+100; npu:0 | 7993.20 | 23.71 | 337.18x | 7989.96/22.55 (354.31x) | 0.13/42.18 | 1/1, finite=True | passed / not recorded | B:independent measured; P:independent measured |
| ya9919/sharp-421m | ~421M | safetensors; FP16 storage, FP32 runtime | sharp_421m/completed | FP32; 10+100; npu:0 | 9370.36 | 29.27 | 320.17x | 9370.36/29.27 (320.17x) | 0.11/34.17 | 1/1, finite=True | passed (historical) / none / not confirmed | B:historical reuse; P:historical reuse |
| ya9919/sharp-421m-3rounds | 421,293,830 elements (~421M) | safetensors; FP16 storage, FP32 runtime | sharp_421m_3rounds/completed | BF16 autocast; 10+100; npu:0 | 10565.39 | 39.96 | 264.41x | 10545.65/38.40 (274.61x) | 0.09/25.03 | 5/5, finite=True | passed / not recorded | B:independent measured; P:independent measured |
| ya9919/sharp-421m-3rounds-mlx | 421,293,830 elements (~421M) | safetensors; FP16 storage, FP32 runtime; MLX source converted to PyTorch | sharp_421m_3rounds_mlx/completed | BF16 autocast; 10+100; npu:0 | 10262.24 | 35.44 | 289.55x | 10258.60/34.14 (300.50x) | 0.10/28.22 | 5/5, finite=True | passed / not recorded | B:independent measured; P:independent measured |
| ya9919/sharp-4b-head-50k | Qwen3.5-4B base + 2,560 head params | Qwen safetensors shards + head.pt | sharp_4b_head_50k/completed | BF16 backbone + FP32 decision head (official protocol); 10+100; 0,1 | 15106.81 | 1012.22 | 14.92x | 15104.94/1009.90 (14.96x) | 0.07/0.99 | 1/1, finite=True | passed / none / not confirmed | B:independent measured; P:independent measured |
| ya9919/sharp-4b-head-200k | Qwen3.5-4B base + 2,560 head params | Qwen safetensors shards + head.pt | sharp_4b_head_200k/completed | BF16 backbone + FP32 decision head; 10+100; ASCEND_RT_VISIBLE_DEVICES=0,1; logical npu:0,npu:1; explicit sync on both | 14966.02 | 1014.58 | 14.75x | 14964.16/1012.58 (14.78x) | 0.07/0.99 | 4/4, finite=True | passed (independent artifact) / none confirmed | B:independent measured; P:independent measured |
| ya9919/sharp-4b-lora-50k | Qwen3.5-4B base + LoRA adapter + 2,560 head params | Qwen safetensors shards + adapter_model.safetensors + head.pt | sharp_4b_lora_50k/completed | BF16; 10+100; ASCEND_RT_VISIBLE_DEVICES=0,1; logical npu:0,npu:1; explicit text layer map with selected CPU offload; visual CPU/meta offload | 14932.27 | 1609.51 | 9.28x | 14930.45/1607.47 (9.29x) | 0.07/0.62 | 4/4, finite=True | passed / none / not confirmed | B:independent measured; P:independent measured |
| ya9919/sharp-4b | Qwen3.5-4B base + LoRA adapter + 2,560 head params | Qwen safetensors shards + adapter_model.safetensors + head.pt | sharp_4b/completed | BF16; 10+20; ASCEND_RT_VISIBLE_DEVICES=0,1; logical npu:0,npu:1; text layers split with selected CPU offload; visual CPU/meta offload | 15391.67 | 1380.05 | 11.15x | 15389.86/1377.82 (11.17x) | 0.06/0.72 | 4/4, finite=True | passed / none / not confirmed | B:independent measured; P:independent measured |
| ya9919/sharp-9b | Qwen3.5-9B base + 18,112,512 LoRA params + 4,096 head params | Qwen safetensors shards + adapter_model.safetensors + head.pt | sharp_9b/completed | BF16; 10+100; npu:0,npu:1,npu:2,npu:3 | 77481.10 | 1658.82 | 46.71x | 77476.74/1656.72 (46.77x) | 0.01/0.60 | 4/4, finite=True | passed / not recorded | B:independent measured; P:independent measured |
| ya9919/sharp-421m-sft-50k | 421,293,830 elements (~421M) | safetensors; FP16 storage, FP32 runtime | sharp_421m_sft_50k/completed | BF16 autocast; 10+100; npu:0 | 9549.16 | 34.43 | 277.38x | 9530.50/33.03 (288.53x) | 0.10/29.05 | 5/5, finite=True | passed / not recorded | B:independent measured; P:independent measured |
| ya9919/sharp-421m-sft-200k | ~421M | safetensors; FP16 storage, FP32 runtime | sharp_421m_sft_200k/completed | native BF16 via torch.autocast; 10+100; npu:0 | 9777.27 | 37.57 | 260.25x | 9759.44/36.06 (270.65x) | 0.10/26.62 | 4/4, finite=True | passed / not recorded | B:independent measured; P:independent measured |
| ya9919/sharp-421m-rlcd-50k | 421,293,830 elements (~421M) | safetensors; FP16 storage, FP32 runtime | sharp_421m_rlcd_50k/completed | BF16 autocast; 10+100; npu:0 | 9859.92 | 34.39 | 286.71x | 9841.60/33.05 (297.80x) | 0.10/29.08 | 5/5, finite=True | passed / not recorded | B:independent measured; P:independent measured |
| ya9919/sharp-421m-rlcd-200k | 421,293,830 elements (~421M) | safetensors; FP16 storage, FP32 runtime | sharp_421m_rlcd_200k/completed | BF16 autocast; 10+100; npu:0 | 9266.18 | 34.51 | 268.48x | 9249.37/33.13 (279.21x) | 0.11/28.97 | 5/5, finite=True | passed / not recorded | B:independent measured; P:independent measured |
| ya9919/sharp-421m-ce-200k | 421,293,830 elements (~421M) | safetensors; FP16 storage, FP32 runtime | sharp_421m_ce_200k/completed | BF16 autocast; 10+100; npu:0 | 9695.06 | 37.54 | 258.27x | 9678.09/35.99 (268.93x) | 0.10/26.64 | 5/5, finite=True | passed / not recorded | B:independent measured; P:independent measured |
| ya9919/sharp-421m-compat | ~421M | safetensors; FP16 storage, FP32 runtime | sharp_421m_compat/completed | FP32; 10+100; npu:0 | 9370.36 | 29.27 | 320.17x | 9370.36/29.27 (320.17x) | 0.11/34.17 | 5/5, finite=True | reused / none / not confirmed | B:historical reuse; P:historical reuse |

## 口径和限制

- sharp-421m 数值来自既有 10 warmup + 100 formal 报告，本轮仅复用并补 entry。
- sharp-421m-compat 与 sharp-421m 权重/结构完全一致，因此复用 Benchmark 和 L1 Profiling；兼容性 5 请求验证单独保留。
- sharp-4b 与 4B head/LoRA 模型使用双 Chip 或 CPU/meta offload；sharp-9b 使用四逻辑 NPU，不能与单 Chip 421M/322M 直接排名。
- 4B LoRA canonical benchmark 为 10 warmup + 20 formal；其他模型多数为 10 + 100，次数差异保留在 JSON protocol 字段。
- fallback=none / not confirmed 仅表示现有采样没有确认 fallback，不是对所有输入形状的绝对证明。

## Profiling 与 fallback 证据

- SHARP-4B-head-200k 有独立 L1 原始目录及解析：`MatrixTriangularSolve` 两设备合计约 943.491 ms、48 次，约占算子设备时间 93%；trace 的 `fallback_ops=[]`、`suspected_fallback_ops=[]`，因此报告为 none confirmed。
- 其余模型的 profiling 状态、层级和 fallback 置信度按各自 summary/报告原值汇总；`none / not confirmed` 不等价于对任意输入的绝对排除。
- 421M compat 的 profiling 是与字节一致 native 421M 的历史复用，兼容性验证与环境 gate 状态分开记录。

## sharp-4b 身份核查

- Hugging Face：ya9919/sharp-4b，revision b193be50a410cf63cf606a8e5c3281057cce9d09。
- 实际方法：Qwen3.5-4B-Base + LoRA adapter + FP32 decision head；base revision 1001bb4d826a52d1f399e183466143f4da7b741b。
- 实际加载路径：models/sharp-4b/qwen3.5-4b-base、adapter/adapter_model.safetensors、head.pt；canonical entry sharp_4b_lora_200k。
- sharp_4b 仅为标准 alias，未复制或修改有效实现和权重。

## sharp-421m-compat 环境 Gate

- 隔离环境 `uv sync --extra ascend` 状态为 environment_failed：10G overlay 在下载可选 Triton/CUDA 依赖时空间不足。
- 证据日志：`/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m_compat/environment_validation.log`。
- 该 gate 失败属于环境容量问题；已有直接 CPU/NPU smoke、权重字节一致性和 5/5 choice 兼容性验证均保留，不能归类为模型推理失败。

## 可复现的规范检查命令

```bash
python /home/naie/.local/share/ascendbridge/repo/adaptation/scripts/check_adaptation.py --adapt sharp_421m --base-dir /home/naie/.local/share/ascendbridge/repo/adaptations
python /home/naie/.local/share/ascendbridge/repo/adaptation/scripts/check_adaptation.py --adapt sharp_4b --base-dir /home/naie/.local/share/ascendbridge/repo/adaptations
python reports/build_final_normalization.py
```

## 产物

- JSON：reports/ascendbridge_final_normalization_20261030.json
- sharp-421m entry：/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_421m
- sharp-4b alias：/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_4b
- sharp-421m manifest：models/sharp-421m/adaptation/standard_entry_manifest.json
- sharp-421m-compat 报告：models/sharp-421m-compat/adaptation/compatibility_report.md
