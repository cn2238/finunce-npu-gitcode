#!/usr/bin/env python3
"""Persist MLX-converted vs native Laya tensor/output comparisons."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parents[1]
ADAPT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def map_key(key: str) -> str:
    for old, new in (
        ("act_head.layers.0.", "act_head.0."),
        ("act_head.layers.2.", "act_head.2."),
        ("scorer.layers.", "scorer."),
        (".self_attn.in_proj.weight", ".self_attn.in_proj_weight"),
        (".self_attn.in_proj.bias", ".self_attn.in_proj_bias"),
    ):
        key = key.replace(old, new)
    return key


def compare_json(a: dict, b: dict) -> dict:
    aa = a["output"]["answers"]["decision01"] if "output" in a else a["answers"]["decision01"]
    bb = b["output"]["answers"]["decision01"] if "output" in b else b["answers"]["decision01"]
    keys = sorted(set(aa["probabilities"]) | set(bb["probabilities"]))
    diffs = {k: abs(float(aa["probabilities"].get(k, 0)) - float(bb["probabilities"].get(k, 0))) for k in keys}
    return {
        "choice_equal": aa.get("choice") == bb.get("choice"),
        "choice_a": aa.get("choice"),
        "choice_b": bb.get("choice"),
        "probability_max_abs_diff": max(diffs.values(), default=0.0),
        "probability_abs_diff": diffs,
        "confidence_abs_diff": abs(float(aa.get("confidence", 0)) - float(bb.get("confidence", 0))),
        "answer_confidence_abs_diff": abs(float(aa.get("answer_confidence", 0)) - float(bb.get("answer_confidence", 0))),
    }


def main() -> None:
    src = ROOT / "model.safetensors"
    native = ROOT.parent / "sharp-322m" / "model.safetensors"
    mlx = load_file(str(src), device="cpu")
    ref = load_file(str(native), device="cpu")
    mismatches = []
    for key, value in mlx.items():
        mapped = map_key(key)
        other = ref.get(mapped)
        if other is None:
            mismatches.append({"key": key, "mapped": mapped, "reason": "missing"})
            continue
        if tuple(value.shape) != tuple(other.shape):
            mismatches.append({"key": key, "mapped": mapped, "reason": "shape", "source": list(value.shape), "native": list(other.shape)})
            continue
        delta = (value.float() - other.float()).abs()
        if delta.numel() and float(delta.max()) != 0.0:
            mismatches.append({"key": key, "mapped": mapped, "reason": "numeric", "max_abs_diff": float(delta.max())})
    for key in ref:
        if key not in {map_key(x) for x in mlx}:
            mismatches.append({"key": key, "reason": "native_extra"})

    results = {}
    for name in ("cpu_result", "npu_result", "native_cpu_result", "native_npu_result"):
        results[name] = json.loads((ADAPT / f"{name}.json").read_text(encoding="utf-8"))
    payload = {
        "source_model": str(src),
        "source_sha256": sha256(src),
        "native_reference": str(native),
        "native_reference_sha256": sha256(native),
        "tensor_count_mlx": len(mlx),
        "tensor_count_native": len(ref),
        "mapped_tensor_mismatch_count": len(mismatches),
        "mapped_tensor_mismatches": mismatches,
        "result_comparisons": {
            "mlx_cpu_vs_native_cpu": compare_json(results["cpu_result"], results["native_cpu_result"]),
            "mlx_npu_vs_native_npu": compare_json(results["npu_result"], results["native_npu_result"]),
            "mlx_cpu_vs_mlx_npu": compare_json(results["cpu_result"], results["npu_result"]),
        },
    }
    (ADAPT / "validation_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
