# SHARP-4B LoRA-50k AscendBridge adaptation

本目录保存 `ya9919/sharp-4b-lora-50k` 的 AscendBridge 适配、CPU/NPU 正确性和性能证据。官方 LoRA adapter 未合并，使用 BF16 Qwen3.5-4B-Base、FP32 归一化特征和 FP32 decision head。由于每 Chip HBM 持续高占用，验证拓扑为 `npu:0,npu:1`，文本层显式分布并有选定文本层 CPU offload，visual 为 CPU/meta offload。

正式中文报告见 `benchmark/sharp4blora50k_cpu_npu_benchmark_profiling_20261028.md`。
