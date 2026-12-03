#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
import json, os, platform, shutil, subprocess, sys
print(json.dumps({'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'torch':__import__('torch').__version__},ensure_ascii=False))
import torch
print({'npu_available':bool(hasattr(torch,'npu') and torch.npu.is_available()),'npu_count':int(torch.npu.device_count()) if hasattr(torch,'npu') and torch.npu.is_available() else 0})
PY
npu-smi info || true
df -h .
