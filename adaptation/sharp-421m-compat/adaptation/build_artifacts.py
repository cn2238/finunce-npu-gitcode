#!/usr/bin/env python3
"""Create immutable download/resource/fallback manifests for the compatibility check."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPT = ROOT / "adaptation"

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()

files = []
for p in sorted(ROOT.rglob("*")):
    if p.is_file() and ".cache" not in p.parts and "adaptation" not in p.parts:
        files.append({"path": str(p.relative_to(ROOT)), "size": p.stat().st_size, "sha256": sha(p)})
manifest = {"model": "ya9919/sharp-421m-compat", "revision": "efeafff28ec6c9ece32b995cfee8ba1522ad5622", "download_endpoint": "https://hf-mirror.com", "downloaded_at_utc": datetime.now(timezone.utc).isoformat(), "files": files, "complete_snapshot": True}
(ADAPT / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

src = Path("/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/models/sharp-421m-mlx/adaptation/benchmark")
trace = json.loads((src / "trace_analysis.json").read_text())
profile = json.loads((src / "profiling_analysis.json").read_text())
manual = json.loads((src / "profiling_manual_summary.json").read_text())
reuse = {"model": "ya9919/sharp-421m-compat", "reused_from": "models/sharp-421m-mlx/adaptation/benchmark", "reason": "model.safetensors byte-identical and encoder/config.json identical; only rl_agent_config.model_name metadata differs", "profiling_repeated": False, "trace_analysis": trace, "profiling_analysis": profile, "manual_summary": {"profile_output": manual.get("profile_output"), "kernel_rows": manual.get("kernel_rows"), "top_kernels": manual.get("top_kernels", [])[:20], "task_type_summary": manual.get("task_type_summary"), "total_api_calls": manual.get("total_api_calls"), "api_rows": manual.get("api_rows")}, "fallback_evidence": {"fallback_ops": trace.get("fallback_ops", []), "suspected_fallback_ops": trace.get("suspected_fallback_ops", []), "fallback_confidence": trace.get("fallback_confidence"), "has_fallback": trace.get("has_fallback"), "has_data_transfer": trace.get("has_data_transfer"), "h2d_count": trace.get("h2d_count"), "d2h_count": trace.get("d2h_count"), "interpretation": "reused graph-equivalent evidence; no new profiling run was mixed into this compatibility validation"}}
(ADAPT / "profiling_reuse.json").write_text(json.dumps(reuse, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"manifest": str(ADAPT / "download_manifest.json"), "profiling_reuse": str(ADAPT / "profiling_reuse.json")}, ensure_ascii=False))
