# 200k adaptation compatibility patch

The upstream `qwen_decision.py` at revision `6cca82b31597b0cc56a1c4e0595d39794781ae95` is preserved at the model root. The adaptation copy adds the same explicit multi-Chip `device_map` support validated for the 50k head-only package: text layers 0-15 on `npu:0`, layers 16-31 on `npu:1`, embedding on `npu:0`, text norm and decision head on `npu:1`, and visual on CPU. It also resolves the actual embedding device for input tensors.

No weights, prompt construction, pooling, normalization, feature BF16 round-trip, attention implementation, or decision-head math were changed. This patch is required because the available per-Chip HBM is lower than the approximately 8.46 GiB single-Chip requirement.
