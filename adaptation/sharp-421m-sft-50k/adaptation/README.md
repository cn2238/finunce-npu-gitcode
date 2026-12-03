# SHARP-421M SFT-50k AscendBridge benchmark

This directory contains the reproducible native Laya CPU/NPU benchmark and independent NPU profiling for `ya9919/sharp-421m-sft-50k` at revision `1e48f26b23b1142b316cc378e0b8254c7de7d341`.

The checkpoint is loaded locally without modifying its original weights. The protocol is native PyTorch Laya with BF16 autocast, Eager execution, `compile=False`, `fast=False`, and Transformer MHA Fast Path disabled. CPU and NPU runs use the same request, 10 warmups, and 100 formal requests. Profiling is a separate process.
