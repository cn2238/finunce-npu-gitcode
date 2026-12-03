# SHARP 17 模型 CPU/NPU 推理性能汇总

生成日期：2026-11-02 UTC。每个模型使用自己的 `example_request.json`；每个设备 10 次 warmup + 60 次正式计时，端到端计时不含模型加载。历史 100 次原始记录取前 60 次形成统一口径，并在来源列明确标注。

| 模型 | CPU mean/P95 ms | NPU mean/P95 ms | 加速比 | CPU/NPU 吞吐 req/s | 输出一致 | 输入来源 SHA（前12） | 数据来源 |
|---|---:|---:|---:|---:|---|---|---|
| sharp-421m-mlx | 9595.09/10585.68 | 27.54/28.35 | 348.46x | 0.104/36.317 | True; finite=True | `3bb1451ad33e` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-322m | 7658.09/7813.45 | 23.36/25.00 | 327.88x | 0.131/42.815 | True; finite=True | `335b6e917f26` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-322m-mlx | 7977.86/8621.05 | 22.36/22.92 | 356.75x | 0.125/44.718 | True; finite=True | `335b6e917f26` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-421m | 9899.34/10419.33 | 27.13/27.74 | 364.94x | 0.101/36.865 | True; finite=True | `3bb1451ad33e` | fresh_10w60f; fresh_10w60f |
| sharp-421m-3rounds | 10597.55/11082.42 | 35.23/44.30 | 300.83x | 0.094/28.387 | True; finite=True | `3bb1451ad33e` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-421m-3rounds-mlx | 10296.53/10976.60 | 33.18/37.17 | 310.35x | 0.097/30.141 | True; finite=True | `3bb1451ad33e` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-4b-head-50k | 15086.52/15854.62 | 1012.05/1012.74 | 14.91x | 0.066/0.988 | True; finite=True | `453ab3915f93` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-4b-head-200k | 14971.53/15836.13 | 1014.38/1015.34 | 14.76x | 0.067/0.986 | True; finite=True | `453ab3915f93` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-4b-lora-50k | 14639.31/15868.56 | 1615.41/1666.24 | 9.06x | 0.068/0.619 | True; finite=True | `453ab3915f93` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-4b | 15391.67/16003.71 | 1421.17/1448.72 | 10.83x | 0.065/0.704 | True; finite=True | `453ab3915f93` | historical_10w20f_fallback_cpu; fresh_10w60f |
| sharp-9b | 77474.46/78663.11 | 1659.03/1722.78 | 46.70x | 0.013/0.603 | True; finite=True | `453ab3915f93` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-421m-sft-50k | 9542.76/9843.39 | 34.56/36.06 | 276.12x | 0.105/28.935 | True; finite=True | `3bb1451ad33e` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-421m-sft-200k | 9768.60/10121.57 | 34.32/42.65 | 284.66x | 0.102/29.140 | True; finite=True | `3bb1451ad33e` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-421m-rlcd-50k | 9836.67/10086.95 | 34.24/35.76 | 287.31x | 0.102/29.208 | True; finite=True | `3bb1451ad33e` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-421m-rlcd-200k | 9240.38/9569.21 | 33.50/35.92 | 275.86x | 0.108/29.854 | True; finite=True | `3bb1451ad33e` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-421m-ce-200k | 9702.97/9857.17 | 34.38/37.92 | 282.19x | 0.103/29.083 | True; finite=True | `3bb1451ad33e` | historical_10w100f_slice_first60; historical_10w100f_slice_first60 |
| sharp-421m-compat | 9899.34/10419.33 | 27.13/27.74 | 364.94x | 0.101/36.865 | True; finite=True | `3bb1451ad33e` | reuse_sharp-421m_fresh; reuse_sharp-421m_fresh |

## 口径与限制

- `mean`、P95 和吞吐均由每个设备选取的 60 条正式样本计算；模型加载时间单独保留在原始 JSON 中，不进入延迟统计。
- `sharp-421m-compat` 的 CPU/NPU 数据复用同一字节级一致的 `sharp-421m` 新测结果，兼容性证据见 `models/sharp-421m-compat/adaptation/compatibility_report.md`。
- 除 `sharp-421m` 与 canonical `sharp-4b` 外，历史完整 100 次原始记录取前 60 次；这避免重跑长时 CPU 实验，来源和原始正式次数在 JSON/CSV 中保留。
- canonical `sharp-4b` CPU 的新 10+60 运行在当前环境超过 70 分钟仍未完成，已中止；因此 CPU 保留已有有效 10+20 历史记录并明确标注为 `historical_10w20f_fallback_cpu`，NPU 使用新完成的 10+60。
- CPU/NPU 使用同一个模型对应的请求；配对模型请求哈希由 `request_mapping_20261102.json` 审计。不同精度、拓扑和 offload 配置之间只做事实并列，不做跨配置排名。
- 本轮 `sharp-4b` NPU 首次运行因 venv 缺少 `scipy`/`attr` 被环境 gate 拦截，补齐运行依赖后 10+60 成功；依赖安装没有修改模型或权重。
