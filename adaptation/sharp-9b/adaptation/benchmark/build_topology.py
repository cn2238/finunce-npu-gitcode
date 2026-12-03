#!/usr/bin/env python3
"""Build the 9B topology index from the recorded hook and map evidence."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
pkg = root.parent
execution = json.loads((root / "execution_topology.json").read_text())
trace = json.loads((root / "trace_analysis.json").read_text())
cpu_diag = json.loads((pkg / "adapter_diagnostic_cpu.json").read_text())
npu_diag = json.loads((pkg / "adapter_diagnostic_npu.json").read_text())

layer_devices = {}
for name, evidence in execution["layers"].items():
    layer_devices[name] = {
        "parameter_devices": evidence.get("parameter_devices", []),
        "input_devices": evidence.get("input_devices", []),
        "output_devices": evidence.get("output_devices", []),
        "calls": evidence.get("calls", 0),
    }

result = {
    "model": "ya9919/sharp-9b",
    "device_spec": execution["device_spec"],
    "visible_devices": execution["visible_devices"],
    "logical_devices": ["npu:0", "npu:1", "npu:2", "npu:3"],
    "physical_topology_note": "The host exposes 8 logical NPUs backed by 16 physical Chips. This run used four logical devices (0-3), not a single-Chip result.",
    "layers": layer_devices,
    "embedding_parameter_devices": execution.get("embedding_parameter_devices", []),
    "norm_parameter_devices": execution.get("norm_parameter_devices", []),
    "head_device": execution.get("head_device"),
    "hf_device_map": execution.get("hf_device_map", {}),
    "cpu_or_meta_parameter_layers": [name for name, value in layer_devices.items() if any(d in ("cpu", "meta") for d in value["parameter_devices"])],
    "execution_evidence": {
        "compute_on_npu": trace["compute_on_npu"],
        "dispatch_on_cpu": trace["dispatch_on_cpu"],
        "confirmed_fallback_ops": trace["confirmed_fallback_ops"],
        "suspected_fallback_ops": trace["suspected_fallback_ops"],
        "fallback_trace_event_count": trace["fallback_trace_event_count"],
        "adapter_hook_calls_cpu": len(cpu_diag.get("enabled", {}).get("lora_hook_calls", [])),
        "adapter_hook_calls_npu": len(npu_diag.get("enabled", {}).get("lora_hook_calls", [])),
    },
}
(root / "topology.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({
    "device_spec": result["device_spec"],
    "layers": len(result["layers"]),
    "cpu_or_meta_parameter_layers": result["cpu_or_meta_parameter_layers"],
    "head_device": result["head_device"],
}, ensure_ascii=False, indent=2))
