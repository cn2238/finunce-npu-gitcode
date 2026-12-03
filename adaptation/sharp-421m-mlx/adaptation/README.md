# SHARP-421M-MLX Ascend NPU adaptation

This adaptation keeps the downloaded `models/sharp-421m-mlx/model.safetensors`
unchanged.  MLX and native Laya use the same 206 FP16 tensors, but a few
container names differ.  `convert_mlx_checkpoint.py` maps those names to the
native PyTorch modules and writes `converted_checkpoint/model.safetensors`.
The conversion does not cast, transpose, quantize, or numerically rewrite any
tensor; the source and converted tensors were checked element-for-element.

`predict_npu.py` loads only the converted checkpoint with the existing Laya
`Agent`, disables Transformer MHA fast path, and runs one synchronized request
on CPU or `npu:0`.  The result files and conversion manifest are kept in this
directory.  The original model directory and the native SHARP-421M results are
not modified.

## Reproduce

```bash
cd /home/naie/work/slai/user-fenfenhzong/finance_npu
./.venvs/sharp-laya-npu/bin/python models/sharp-421m-mlx/adaptation/convert_mlx_checkpoint.py
./.venvs/sharp-laya-npu/bin/python models/sharp-421m-mlx/adaptation/predict_npu.py \
  --device cpu --output models/sharp-421m-mlx/adaptation/cpu_result.json
./.venvs/sharp-laya-npu/bin/python models/sharp-421m-mlx/adaptation/predict_npu.py \
  --device npu:0 --output models/sharp-421m-mlx/adaptation/npu_result.json
```
