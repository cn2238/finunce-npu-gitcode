#!/usr/bin/env python3
"""Byte- and tensor-level compatibility check against the existing SHARP-421M."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / "sharp-421m"
COMPAT = ROOT
OUT = Path(__file__).resolve().parent / "compatibility_check.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def schema(path: Path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return {k: {"shape": list(f.get_tensor(k).shape), "dtype": str(f.get_tensor(k).dtype)} for k in f.keys()}


def tensor_diffs(a: Path, b: Path):
    max_abs = 0.0
    sum_abs = 0.0
    count = 0
    differing = 0
    with safe_open(str(a), framework="pt", device="cpu") as fa, safe_open(str(b), framework="pt", device="cpu") as fb:
        for key in fa.keys():
            x, y = fa.get_tensor(key), fb.get_tensor(key)
            d = (x.float() - y.float()).abs()
            m = float(d.max().item()) if d.numel() else 0.0
            max_abs = max(max_abs, m)
            sum_abs += float(d.sum().item())
            count += d.numel()
            differing += int((d != 0).sum().item())
    return {"max_abs": max_abs, "sum_abs": sum_abs, "elements": count, "differing_elements": differing}


def main():
    files = ["encoder/config.json", "example_request.json", "requirements.txt", "model.safetensors"]
    file_rows = []
    for rel in files:
        a, b = REFERENCE / rel, COMPAT / rel
        file_rows.append({"file": rel, "reference_sha256": sha(a), "compat_sha256": sha(b), "byte_identical": a.read_bytes() == b.read_bytes(), "size_reference": a.stat().st_size, "size_compat": b.stat().st_size})
    with (REFERENCE / "rl_agent_config.json").open() as f: ref_cfg = json.load(f)
    with (COMPAT / "rl_agent_config.json").open() as f: compat_cfg = json.load(f)
    cfg_keys = sorted(set(ref_cfg) | set(compat_cfg))
    cfg_diffs = [{"key": k, "reference": ref_cfg.get(k), "compat": compat_cfg.get(k)} for k in cfg_keys if ref_cfg.get(k) != compat_cfg.get(k)]
    ref_schema = schema(REFERENCE / "model.safetensors")
    compat_schema = schema(COMPAT / "model.safetensors")
    payload = {
        "reference_model": "models/sharp-421m",
        "compat_model": "models/sharp-421m-compat",
        "reference_revision": "recorded local SHARP-421M snapshot; source repository revision is in its report",
        "compat_revision": "efeafff28ec6c9ece32b995cfee8ba1522ad5622",
        "compat_model_sha256": sha(COMPAT / "model.safetensors"),
        "files": file_rows,
        "tensor_schema_identical": ref_schema == compat_schema,
        "tensor_schema_reference": {"count": len(ref_schema), "parameters": sum(__import__('math').prod(v['shape']) for v in ref_schema.values())},
        "tensor_value_diff": tensor_diffs(REFERENCE / "model.safetensors", COMPAT / "model.safetensors"),
        "rl_agent_config_differences": cfg_diffs,
        "configuration_compatibility": "compatible_metadata_only" if cfg_diffs == [{"key": "model_name", "reference": "fin-laya-6-rounds", "compat": "fin-laya"}] else "requires_review",
        "benchmark_reused": True,
        "profiling_reused": True,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
