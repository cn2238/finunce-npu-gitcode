#!/usr/bin/env python3
"""Convert the MLX checkpoint's container names to native Laya/PyTorch names.

The tensor bytes are kept unchanged (including FP16 dtype).  The original MLX
checkpoint is read-only; the converted checkpoint is written to the adaptation
directory and is the only file consumed by the PyTorch/NPU validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def map_key(key: str) -> str:
    replacements = (
        ("act_head.layers.0.", "act_head.0."),
        ("act_head.layers.2.", "act_head.2."),
        ("scorer.layers.", "scorer."),
        (".self_attn.in_proj.weight", ".self_attn.in_proj_weight"),
        (".self_attn.in_proj.bias", ".self_attn.in_proj_bias"),
    )
    for old, new in replacements:
        key = key.replace(old, new)
    return key


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    model_root = Path(__file__).resolve().parents[1]
    source = (args.source or (model_root / "model.safetensors")).resolve()
    output_root = (args.output or (model_root / "adaptation" / "converted_checkpoint")).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / "model.safetensors"
    if output.exists() and not args.force:
        raise SystemExit(f"output exists: {output}; use --force to replace it")

    source_weights = load_file(str(source), device="cpu")
    converted = {map_key(k): v.contiguous() for k, v in source_weights.items()}
    if len(converted) != len(source_weights) or len(set(converted)) != len(converted):
        raise RuntimeError("parameter-name mapping produced duplicate keys")
    save_file(
        converted,
        str(output),
        metadata={
            "source_format": "laya-mlx",
            "source_sha256": sha256(source),
            "conversion": "container-key-remap-only",
        },
    )

    # The runtime needs these metadata/tokenizer files beside the converted weights.
    for rel in ("rl_agent_config.json", "encoder/config.json", "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json"):
        src = model_root / rel
        dst = output_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    manifest = {
        "format": "laya-mlx-to-pytorch-key-remap",
        "source_model": str(source),
        "source_sha256": sha256(source),
        "converted_model": str(output),
        "converted_sha256": sha256(output),
        "tensor_count": len(source_weights),
        "source_dtype": sorted({str(v.dtype) for v in source_weights.values()}),
        "converted_dtype": sorted({str(v.dtype) for v in converted.values()}),
        "mapping": {
            "act_head.layers.0.*": "act_head.0.*",
            "act_head.layers.2.*": "act_head.2.*",
            "scorer.layers.*": "scorer.*",
            "*.self_attn.in_proj.weight": "*.self_attn.in_proj_weight",
            "*.self_attn.in_proj.bias": "*.self_attn.in_proj_bias",
        },
        "weights_converted": True,
        "numeric_rewrite": False,
    }
    (output_root.parent / "conversion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
