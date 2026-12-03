# SHARP-421M SFT-200k AscendBridge adaptation

This directory runs the native `ya9919/sharp-421m-sft-200k` Laya checkpoint from the parent package directory. The checkpoint is pinned to revision `e911ddb292bf94fedfddf24af40a1f8192b714c2` and is loaded locally; no original weights are rewritten.

The baseline is Eager PyTorch with `compile=False`, `fast=False`, Transformer MHA Fast Path disabled, and BF16 autocast around the native Agent call. The CPU and NPU benchmark processes each use 10 warmups and 100 formal requests. Profiling is a separate NPU process using torch_npu L1 with CPU+NPU activities.

The target repository did not ship `example_request.json`; the request in the parent package is the unchanged synthetic request from the local SHARP-421M baseline and its provenance is recorded in the manifest/report.
