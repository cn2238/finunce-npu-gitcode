# SHARP 4B head-only 200k AscendBridge adaptation

Independent adaptation for `ya9919/sharp-4b-head-200k`, revision `6cca82b31597b0cc56a1c4e0595d39794781ae95`. It uses the local Qwen3.5-4B-Base revision recorded in the benchmark manifest. The official head-only protocol is preserved: BF16 backbone, FP32 shared scalar head, SDPA, complete candidate prompts, last non-padding pooling, L2 normalization and BF16 feature round-trip.

Because each Chip has only about 5 GiB available HBM while a single-chip load requires about 8.46 GiB, the validated deployment uses two logical Chips (`npu:0,npu:1`) with explicit layer placement and visual CPU/meta offload. The root model `qwen_decision.py` is the upstream file; `models/sharp-4b-head-200k/adaptation/qwen_decision.py` contains only the documented device-map compatibility patch.
