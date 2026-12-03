# finunce-npu 适配与全量运行审计资料

本仓库目录保存模型本机适配的关键参数、转换/验证/benchmark 结果、报告，以及 S²-MAS 2M 全量运行的最终验收证据。

## 保留内容

- `adaptation/`：各模型的适配说明、脚本、配置、转换清单、验证结果、benchmark 汇总和报告；其中 `adaptation/report/` 保存跨模型汇总和关键适配节点结果。
- `npu-20261202-122651-full-uninterrupted/`：全量运行的 `status.json`、`aggregate_summary.json`、`timing_events.jsonl`、模型/persona 元数据、输入配置、2000 个 shard 的 `summary.json` 和最终性能报告。

模型权重、转换 checkpoint 权重、tokenizer/模型运行资产、依赖副本、原始 profiling 数据、逐片预测/ledger 压缩归档、MAS 运行状态和临时进程日志已从此 GitHub 准备目录中移除。

具体移除路径、大小和原因见 `CURATION_MANIFEST.json`；之前模型权重省略记录见 `adaptation/OMITTED_MODEL_ARTIFACTS.json`。源项目和原始 RUN 未被修改。
