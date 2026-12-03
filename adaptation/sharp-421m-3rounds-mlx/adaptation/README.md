# SHARP-421M-3rounds-MLX AscendBridge adaptation

This adaptation keeps the downloaded `models/sharp-421m-3rounds-mlx/model.safetensors`
unchanged. The MLX checkpoint contains 206 FP16 tensors. `convert_mlx_checkpoint.py`
only remaps container names to the native PyTorch Laya module names and writes
`adaptation/converted_checkpoint/model.safetensors`; it does not cast, transpose,
quantize, or numerically rewrite tensors. The converted tensors were checked
against the native three-round checkpoint element by element.

The CPU/NPU tests use the converted checkpoint with the existing Laya `Agent`,
BF16 autocast, Eager mode, `fast=False`, `compile=False`, and Transformer MHA
Fast Path disabled. MLX runtime itself is not used on Ascend.

## Reproduce

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
PY=.venvs/sharp-laya-npu/bin/python
$PY models/sharp-421m-3rounds-mlx/adaptation/convert_mlx_checkpoint.py
$PY models/sharp-421m-3rounds-mlx/adaptation/validate_conversion.py \
  --output models/sharp-421m-3rounds-mlx/adaptation/validation.json
$PY models/sharp-421m-3rounds-mlx/adaptation/predict_npu.py --device cpu \
  --output models/sharp-421m-3rounds-mlx/adaptation/cpu_result.json
$PY models/sharp-421m-3rounds-mlx/adaptation/predict_npu.py --device npu:0 \
  --output models/sharp-421m-3rounds-mlx/adaptation/npu_result.json
```

Benchmark and profiling outputs are under `adaptation/benchmark/`.
