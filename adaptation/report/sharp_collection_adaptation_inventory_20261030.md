# S²-MAS Models · sharp 本机适配清单

检查日期：2026-10-30 UTC

Collection：`ya9919/s-mas-models-sharp-6ad68009810d66654272d854`；模型数：17。

| 模型 | 本机模型 | 本地适配/报告 | AscendBridge entry | 状态 | 备注 |
|---|---:|---:|---|---|---|
| `ya9919/sharp-421m-mlx` | 是 | 是 | `sharp_421m_mlx` | `completed` |  |
| `ya9919/sharp-322m` | 是 | 是 | `sharp_322m` | `completed` |  |
| `ya9919/sharp-322m-mlx` | 是 | 是 | `sharp_322m_mlx` | `completed` |  |
| `ya9919/sharp-421m` | 是 | 是 | `—` | `missing` | 有 CPU/NPU Benchmark、Profiling 和验证报告；未建立标准 `sharp_421m` entry |
| `ya9919/sharp-421m-3rounds` | 是 | 是 | `sharp_421m_3rounds` | `completed` |  |
| `ya9919/sharp-421m-3rounds-mlx` | 是 | 是 | `sharp_421m_3rounds_mlx` | `completed` |  |
| `ya9919/sharp-4b-head-50k` | 是 | 是 | `sharp_4b_head_50k` | `completed` |  |
| `ya9919/sharp-4b-head-200k` | 是 | 是 | `sharp_4b_head_200k` | `completed` |  |
| `ya9919/sharp-4b-lora-50k` | 是 | 是 | `sharp_4b_lora_50k` | `completed` |  |
| `ya9919/sharp-4b` | 是 | 是 | `sharp_4b_lora_200k` | `completed` | 使用 `sharp_4b_lora_200k`；双 Chip/CPU offload，正式 20 次 |
| `ya9919/sharp-9b` | 是 | 是 | `sharp_9b` | `completed` |  |
| `ya9919/sharp-421m-sft-50k` | 是 | 是 | `sharp_421m_sft_50k` | `completed` |  |
| `ya9919/sharp-421m-sft-200k` | 是 | 是 | `sharp_421m_sft_200k` | `completed` |  |
| `ya9919/sharp-421m-rlcd-50k` | 是 | 是 | `sharp_421m_rlcd_50k` | `completed` |  |
| `ya9919/sharp-421m-rlcd-200k` | 是 | 是 | `sharp_421m_rlcd_200k` | `completed` |  |
| `ya9919/sharp-421m-ce-200k` | 是 | 是 | `sharp_421m_ce_200k` | `completed` |  |
| `ya9919/sharp-421m-compat` | 是 | 是 | `sharp_421m_compat` | `completed` | 兼容性验证通过；隔离 uv gate 因 overlay 磁盘不足失败，直接 smoke 通过 |

## 判定

- Collection 中的 17 个模型本机目录均存在。
- 16 个模型有 `.status.json=status=completed` 的 AscendBridge entry（`sharp-4b` 使用别名 `sharp_4b_lora_200k`）。
- `sharp-421m` 没有标准 AscendBridge entry，但已有真实 CPU/NPU 验证、Benchmark 和 Profiling 报告；按“已完成 NPU 适配验证”计为已适配，若要求统一标准 entry，则需补建目录。
- 各模型的 Benchmark 统计口径和 NPU 拓扑不同，不能直接横向比较；详情以各自 adaptation/benchmark 报告为准。
