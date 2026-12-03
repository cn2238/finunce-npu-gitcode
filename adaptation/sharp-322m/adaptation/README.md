# SHARP-322M AscendBridge adaptation

This adaptation runs the native PyTorch/Laya SHARP-322M checkpoint in FP32 Eager mode on Ascend NPU. The `models` link points to the immutable downloaded model directory in the finance project. `demo.py --smoke-test` loads one Agent, disables Transformer MHA Fast Path, performs one synchronized NPU inference, and verifies parameter placement.

The validated runtime is the existing `sharp-laya-npu` environment (Python 3.12.13, PyTorch 2.12.0+cpu, torch_npu 2.12.0, CANN 9.1.0). No quantization, AMP, compile, optimization, or custom Ascend C kernel is used.
