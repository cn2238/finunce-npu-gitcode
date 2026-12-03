#!/usr/bin/env python3
"""Create the reviewable SHARP-9B benchmark/profiling summary from raw JSON."""
import json
from pathlib import Path
root = Path(__file__).resolve().parent
manifest = json.loads((root / "model_manifest.json").read_text())
cpu = json.loads((root / "cpu.json").read_text())
npu = json.loads((root / "npu.json").read_text())
corr = json.loads((root / "correctness.json").read_text())
topology = json.loads((root / "topology.json").read_text())
profiling = json.loads((root / "profiling_metadata.json").read_text())
profile_analysis = json.loads((root / "profiling_analysis_custom.json").read_text())
trace = json.loads((root / "trace_analysis.json").read_text())

def stats(record, stage):
    return record["stage_stats"][stage]

def stability(record):
    rows = record.get("raw_records", [])
    if not rows:
        return {}
    first = rows[0]["output"]
    choices = [r["output"]["prediction"] for r in rows]
    return {"formal_count": len(rows), "unique_choices": sorted(set(choices)), "all_choices_same": len(set(choices)) == 1, "all_finite": all(bool(r.get("finite")) for r in rows), "max_logit_drift_vs_first": max(max(abs(float(a)-float(b)) for a,b in zip(r["output"]["logits"], first["logits"])) for r in rows), "max_probability_drift_vs_first": max(max(abs(float(a)-float(b)) for a,b in zip(r["output"]["probabilities"], first["probabilities"])) for r in rows)}

def compact(record):
    return {"tag": record["tag"], "device_spec": record["device_spec"], "resolved_input_device": record["resolved_input_device"], "warmup_requested": record["warmup_requested"], "warmup_completed": record["warmup_completed"], "formal_requested": record["formal_requested"], "formal_completed": record["formal_completed"], "model_loading_ms": record["model_loading_ms"], "stage_stats": record["stage_stats"], "parameter_devices": record.get("parameter_devices", []), "head_device": record.get("head_device"), "errors": record.get("errors", []), "stability": stability(record), "config": record.get("config", {}), "output_last": record.get("output_last")}

def historical(path, label, note):
    p = Path(path)
    if not p.exists(): return {"model": label, "source": str(p), "available": False, "note": note}
    d = json.loads(p.read_text())
    if "stage_stats" in d:
        stage = d["stage_stats"]
        return {"model": label, "source": str(p), "available": True, "formal": d.get("formal_completed"), "warmup": d.get("warmup_completed"), "device": d.get("device_spec"), "loading_ms": d.get("model_loading_ms"), "e2e": stage.get("e2e_ms"), "forward": stage.get("forward_ms"), "note": note}
    stage = d.get("phase_metrics", {})
    return {"model": label, "source": str(p), "available": True, "formal": d.get("formal_repeats"), "warmup": d.get("warmup_count"), "device": d.get("device_resolved"), "loading_ms": d.get("model_loading_time_ms"), "e2e": stage.get("e2e_ms"), "forward": stage.get("forward_ms"), "note": note}

summary = {
    "model": "ya9919/sharp-9b", "alias": "SHARP-9B, LoRA-200k", "package_revision": manifest["package_revision"], "base_model": manifest["base_model"], "base_revision": manifest["base_revision"],
    "model_identity": {"layers": manifest["base_config"]["num_hidden_layers"], "hidden_size": manifest["base_config"]["hidden_size"], "base_weight_bytes": manifest["base_config"]["total_weight_bytes"], "adapter_parameter_count": manifest["adapter_tensors"]["parameter_count"], "adapter_dtype": sorted(set(manifest["adapter_tensors"]["dtypes"].values())), "head_shape": manifest["head"]["shape"], "head_dtype": manifest["head"]["dtype"], "request_sha256": manifest["request"]["sha256"]},
    "protocol": {"backbone": "BF16", "adapter": "PEFT default FP32, unmerged", "normalized_feature": "FP32", "decision_head": "FP32", "attention": "SDPA", "mode": "Eager", "compile": False, "mha_fastpath": False, "use_cache": False, "max_length": 2048, "warmup": 10, "formal": 100, "row_batch_size": 1, "candidate_batch_size": 2, "candidate_count": 2, "same_request": True},
    "cpu": compact(cpu), "npu": compact(npu),
    "speedup": {"forward_mean_cpu_div_npu": stats(cpu,"forward_ms")["mean_ms"] / stats(npu,"forward_ms")["mean_ms"], "e2e_mean_cpu_div_npu": stats(cpu,"e2e_ms")["mean_ms"] / stats(npu,"e2e_ms")["mean_ms"], "throughput_npu_div_cpu": stats(npu,"e2e_ms")["throughput_req_per_s"] / stats(cpu,"e2e_ms")["throughput_req_per_s"]},
    "correctness": corr, "topology": topology,
    "profiling": {"metadata": profiling, "analysis": profile_analysis, "trace_analysis": trace, "raw_profile_dir": profiling["profile_dir"]},
    "resource_summary": "resource_summary.json",
    "adaptation_artifacts": {"ascendbridge_status": "/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_9b/.status.json", "topology": "topology.json", "model_manifest": "model_manifest.json", "correctness": "../correctness.json"},
    "historical_comparison": [
        historical(root.parents[2]/"sharp-421m-mlx/adaptation/benchmark/cpu.json", "SHARP-421M-MLX CPU", "100 formal; FP32 runtime from FP16 MLX source; different source/protocol."),
        historical(root.parents[2]/"sharp-421m-mlx/adaptation/benchmark/npu.json", "SHARP-421M-MLX NPU", "100 formal; historical single npu:0; topology/input/source differ."),
        historical(root.parents[2]/"sharp-322m-mlx/adaptation/benchmark/cpu.json", "SHARP-322M-MLX CPU", "100 formal; FP32 runtime from FP16 MLX source; different source/protocol."),
        historical(root.parents[2]/"sharp-322m-mlx/adaptation/benchmark/npu.json", "SHARP-322M-MLX NPU", "100 formal; historical single npu:0; topology/input/source differ."),
        historical(root.parents[2]/"sharp-4b-head-50k/adaptation/benchmark/cpu.json", "SHARP-4B head-50k CPU", "10 warmup + 100 formal; different model/head protocol."),
        historical(root.parents[2]/"sharp-4b-head-50k/adaptation/benchmark/npu.json", "SHARP-4B head-50k NPU", "10 warmup + 100 formal; two logical NPU devices; different protocol."),
        historical(root.parents[2]/"sharp-4b-head-200k/adaptation/benchmark/cpu.json", "SHARP-4B head-200k CPU", "10 warmup + 100 formal; different model/head protocol."),
        historical(root.parents[2]/"sharp-4b-head-200k/adaptation/benchmark/npu.json", "SHARP-4B head-200k NPU", "10 warmup + 100 formal; two logical NPU devices; different protocol."),
        historical(root.parents[2]/"sharp-4b-lora-50k/adaptation/benchmark/cpu.json", "SHARP-4B LoRA-50k CPU", "10 warmup + 100 formal; different model/head protocol."),
        historical(root.parents[2]/"sharp-4b-lora-50k/adaptation/benchmark/npu.json", "SHARP-4B LoRA-50k NPU", "10 warmup + 100 formal; two logical NPU devices; different protocol."),
        historical(root.parents[2]/"sharp-4b/adaptation/benchmark/cpu.json", "SHARP-4B LoRA-200k CPU", "10 warmup + 20 formal only; never treat as 100."),
        historical(root.parents[2]/"sharp-4b/adaptation/benchmark/npu.json", "SHARP-4B LoRA-200k NPU", "10 warmup + 20 formal only; never treat as 100."),
    ],
    "accuracy": {"available": False, "reason": "qa_examples.json omits original household state; constructed inputs have no independent true labels."},
    "limitations": ["Four-logical-device NPU baseline, not a single-Chip result; persistent HBM occupancy prevented a single-Chip test.", "Layers 24-31 are CPU/meta in the static map and are staged at execution; hooks observed NPU inputs/outputs and no CPU text-layer forward.", "causal_conv1d and flash-linear-attention packages were unavailable; Qwen3.5 reference implementations were measured.", "CPU Fast Path was not measured; no optimization was applied."]
}
(root/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"cpu_e2e_mean_ms":stats(cpu,"e2e_ms")["mean_ms"],"npu_e2e_mean_ms":stats(npu,"e2e_ms")["mean_ms"],"forward_speedup":summary["speedup"]["forward_mean_cpu_div_npu"],"e2e_speedup":summary["speedup"]["e2e_mean_cpu_div_npu"],"formal":[cpu["formal_completed"],npu["formal_completed"]]}, ensure_ascii=False, indent=2))
