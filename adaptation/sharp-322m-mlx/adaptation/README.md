# SHARP-322M-MLX Ascend NPU adaptation

This adaptation keeps the downloaded MLX checkpoint in `models/sharp-322m-mlx/model.safetensors` unchanged. The conversion maps the MLX container names to native Laya/PyTorch module names and writes a separate `adaptation/converted_checkpoint/model.safetensors`; it does not cast, transpose, quantize, or numerically rewrite tensors. The conversion manifest records SHA-256, shape, dtype and elementwise checks.

`predict_npu.py` runs one correctness request through the existing Laya `Agent` on CPU or `npu:0`, with FP32 runtime compute, Eager mode, `fast=False`, `compile=False`, and Transformer MHA Fast Path disabled. `benchmark/benchmark.py` separates model loading, preprocessing, synchronized forward, postprocessing and end-to-end latency, with 10 warmups and 100 formal requests. `benchmark/profile_npu.py` runs an independent L1 `torch_npu.profiler` collection; profiling timings are excluded from the benchmark statistics.

The AscendBridge adaptation is mirrored at `/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_322m_mlx` and links its `models` entry to this converted checkpoint.

## Reproduce

```bash
cd /home/naie/work/slai/user-fenfenhzong/finance_npu
.venvs/sharp-laya-npu/bin/python models/sharp-322m-mlx/adaptation/convert_mlx_checkpoint.py
.venvs/sharp-laya-npu/bin/python models/sharp-322m-mlx/adaptation/predict_npu.py --device cpu --output models/sharp-322m-mlx/adaptation/cpu_result.json
.venvs/sharp-laya-npu/bin/python models/sharp-322m-mlx/adaptation/predict_npu.py --device npu:0 --output models/sharp-322m-mlx/adaptation/npu_result.json
.venvs/sharp-laya-npu/bin/python models/sharp-322m-mlx/adaptation/benchmark/benchmark.py --device cpu --output models/sharp-322m-mlx/adaptation/benchmark/cpu.json
.venvs/sharp-laya-npu/bin/python models/sharp-322m-mlx/adaptation/benchmark/benchmark.py --device npu:0 --output models/sharp-322m-mlx/adaptation/benchmark/npu.json
.venvs/sharp-laya-npu/bin/python models/sharp-322m-mlx/adaptation/benchmark/profile_npu.py --output-dir models/sharp-322m-mlx/adaptation/benchmark/profiling
```
