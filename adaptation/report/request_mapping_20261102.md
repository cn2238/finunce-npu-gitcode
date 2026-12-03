# SHARP 请求与本地测试入口对应关系

生成日期：2026-11-02 UTC；模型数：17。

## 检查结论

- 所有模型都有可解析的 `example_request.json`：`True`。
- 所有模型都有本地 benchmark 入口或历史汇总：`True`。
- 421M native/MLX 配对请求 SHA-256 完全一致：`True`。
- 322M native/MLX 配对请求 SHA-256 完全一致：`True`。
- 421M 微调配对请求 SHA-256 完全一致：`True`。
- 4B/9B 配对请求 SHA-256 完全一致：`True`。

## 模型对应关系

| 模型 | 请求 SHA-256（前 12 位） | 请求来源 | QA | 本地 benchmark | AscendBridge | 历史汇总 |
|---|---|---|---|---|---|---|
| sharp-421m-mlx | `3bb1451ad33e` | `models/sharp-421m-mlx/example_request.json` (state_questions) | missing | models/sharp-421m-mlx/adaptation/benchmark/benchmark.py | `sharp_421m_mlx` (completed) | models/sharp-421m-mlx/adaptation/benchmark/summary.json |
| sharp-322m | `335b6e917f26` | `models/sharp-322m/example_request.json` (state_questions) | present | none | `sharp_322m` (completed) | models/sharp-322m/benchmark/summary.json |
| sharp-322m-mlx | `335b6e917f26` | `models/sharp-322m-mlx/example_request.json` (state_questions) | present | models/sharp-322m-mlx/adaptation/benchmark/benchmark.py | `sharp_322m_mlx` (completed) | models/sharp-322m-mlx/adaptation/benchmark/summary.json |
| sharp-421m | `3bb1451ad33e` | `models/sharp-421m/example_request.json` (state_questions) | missing | none | `sharp_421m` (completed) | none |
| sharp-421m-3rounds | `3bb1451ad33e` | `models/sharp-421m-3rounds/example_request.json` (state_questions) | present | models/sharp-421m-3rounds/adaptation/benchmark/benchmark.py | `sharp_421m_3rounds` (completed) | models/sharp-421m-3rounds/adaptation/benchmark/summary.json |
| sharp-421m-3rounds-mlx | `3bb1451ad33e` | `models/sharp-421m-3rounds-mlx/example_request.json` (state_questions) | present | models/sharp-421m-3rounds-mlx/adaptation/benchmark/benchmark.py | `sharp_421m_3rounds_mlx` (completed) | models/sharp-421m-3rounds-mlx/adaptation/benchmark/summary.json |
| sharp-4b-head-50k | `453ab3915f93` | `models/sharp-4b-head-50k/example_request.json` (functional_qid) | present | models/sharp-4b-head-50k/adaptation/benchmark/benchmark.py | `sharp_4b_head_50k` (completed) | models/sharp-4b-head-50k/adaptation/benchmark/summary.json |
| sharp-4b-head-200k | `453ab3915f93` | `models/sharp-4b-head-200k/example_request.json` (functional_qid) | present | models/sharp-4b-head-200k/adaptation/benchmark/benchmark.py | `sharp_4b_head_200k` (completed) | models/sharp-4b-head-200k/adaptation/benchmark/summary.json |
| sharp-4b-lora-50k | `453ab3915f93` | `models/sharp-4b-lora-50k/example_request.json` (functional_qid) | present | models/sharp-4b-lora-50k/adaptation/benchmark/benchmark.py | `sharp_4b_lora_50k` (completed) | models/sharp-4b-lora-50k/adaptation/benchmark/summary.json |
| sharp-4b | `453ab3915f93` | `models/sharp-4b/example_request.json` (functional_qid) | present | models/sharp-4b/adaptation/benchmark/benchmark.py | `sharp_4b` (completed) | models/sharp-4b/adaptation/benchmark/summary.json |
| sharp-9b | `453ab3915f93` | `models/sharp-9b/example_request.json` (functional_qid) | present | models/sharp-9b/adaptation/benchmark/benchmark.py | `sharp_9b` (completed) | models/sharp-9b/adaptation/benchmark/summary.json |
| sharp-421m-sft-50k | `3bb1451ad33e` | `models/sharp-421m-sft-50k/example_request.json` (state_questions) | present | models/sharp-421m-sft-50k/adaptation/benchmark/benchmark.py | `sharp_421m_sft_50k` (completed) | models/sharp-421m-sft-50k/adaptation/benchmark/summary.json |
| sharp-421m-sft-200k | `3bb1451ad33e` | `models/sharp-421m-sft-200k/example_request.json` (state_questions) | present | models/sharp-421m-sft-200k/adaptation/benchmark/benchmark.py | `sharp_421m_sft_200k` (completed) | models/sharp-421m-sft-200k/adaptation/benchmark/summary.json |
| sharp-421m-rlcd-50k | `3bb1451ad33e` | `models/sharp-421m-rlcd-50k/example_request.json` (state_questions) | present | models/sharp-421m-rlcd-50k/adaptation/benchmark/benchmark.py | `sharp_421m_rlcd_50k` (completed) | models/sharp-421m-rlcd-50k/adaptation/benchmark/summary.json |
| sharp-421m-rlcd-200k | `3bb1451ad33e` | `models/sharp-421m-rlcd-200k/example_request.json` (state_questions) | present | models/sharp-421m-rlcd-200k/adaptation/benchmark/benchmark.py | `sharp_421m_rlcd_200k` (completed) | models/sharp-421m-rlcd-200k/adaptation/benchmark/summary.json |
| sharp-421m-ce-200k | `3bb1451ad33e` | `models/sharp-421m-ce-200k/example_request.json` (state_questions) | present | models/sharp-421m-ce-200k/adaptation/benchmark/benchmark.py | `sharp_421m_ce_200k` (completed) | models/sharp-421m-ce-200k/adaptation/benchmark/summary.json |
| sharp-421m-compat | `3bb1451ad33e` | `models/sharp-421m-compat/example_request.json` (state_questions) | present | none | `sharp_421m_compat` (completed) | none |

421M 请求组：sharp-421m-mlx, sharp-421m, sharp-421m-3rounds, sharp-421m-3rounds-mlx, sharp-421m-sft-50k, sharp-421m-sft-200k, sharp-421m-rlcd-50k, sharp-421m-rlcd-200k, sharp-421m-ce-200k, sharp-421m-compat
322M 请求组：sharp-322m, sharp-322m-mlx
4B/9B 请求组：sharp-4b-head-50k, sharp-4b-head-200k, sharp-4b-lora-50k, sharp-4b, sharp-9b

`qa_examples.json` 仅作为请求来源核查；性能计时统一使用每个模型的 `example_request.json`。4B/9B 请求在 Model Card 缺少原始 respondent state 时，沿用本地文件明确标注的 functional testing 构造请求。
