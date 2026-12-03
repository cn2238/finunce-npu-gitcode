# 模型适配审计资料副本

本目录中的模型资料复制自 `finance_npu/models`，用于审计各模型的本机适配过程和结果。每个模型目录均保留适配脚本、转换清单、验证输出、benchmark/profiling 结果、日志、报告、配置文件和 tokenizer 元数据。

`report/` 保存复制自 `finance_npu/reports` 的跨模型结果，包括 17 个模型的最终适配状态、请求映射、CPU/NPU 性能汇总、代表性 benchmark 报告，以及环境和设备检查快照。

为避免重复占用空间，本目录有意省略了模型权重、转换后 checkpoint 的权重文件、可训练的 adapter/head 权重、缓存和自动生成的 Python 字节码。

源目录未被修改。被省略文件的具体路径、大小和省略原因记录在 `OMITTED_MODEL_ARTIFACTS.json` 中。
