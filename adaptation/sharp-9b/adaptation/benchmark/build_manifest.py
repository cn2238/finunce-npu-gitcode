#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json, os, platform, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
BASE = ROOT / 'qwen3.5-9b'
PACKAGE_REV = '13d2f1e13cf5d40f2aaaac7846db6cff1b67e9e0'
BASE_REV = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
def sha(path: Path) -> dict:
    h = hashlib.sha256(); size = 0
    with path.open('rb') as f:
        for block in iter(lambda: f.read(32 * 1024 * 1024), b''):
            h.update(block); size += len(block)
    return {'sha256': h.hexdigest(), 'bytes': size}
def describe_files(root: Path, names: list[str]) -> dict:
    out = {}
    for name in names:
        path = root / name
        out[name] = {'exists': path.is_file(), **(sha(path) if path.is_file() else {})}
    return out
package_files = ['README.md','LICENSE','decision_config.json','release_metadata.json','qwen_decision.py','head.pt','qa_examples.json','example_request.json','adapter/adapter_config.json','adapter/adapter_model.safetensors']
base_files = ['config.json','configuration.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','merges.txt','vocab.json','preprocessor_config.json','video_preprocessor_config.json'] + [f'model.safetensors-0000{i}-of-00004.safetensors' for i in range(1,5)]
res = {'package_model':'ya9919/sharp-9b','package_revision':PACKAGE_REV,'base_model':'Qwen/Qwen3.5-9B','base_revision':BASE_REV,'package_files':describe_files(ROOT,package_files),'base_files':describe_files(BASE,base_files),'decision_config':json.loads((ROOT/'decision_config.json').read_text()),'release_metadata':json.loads((ROOT/'release_metadata.json').read_text())}
config = json.loads((BASE/'config.json').read_text()); tc = config['text_config']
res['base_config'] = {'model_type':config.get('model_type'),'num_hidden_layers':tc.get('num_hidden_layers'),'hidden_size':tc.get('hidden_size'),'intermediate_size':tc.get('intermediate_size'),'num_attention_heads':tc.get('num_attention_heads'),'layer_types':tc.get('layer_types'),'total_weight_bytes':json.loads((BASE/'model.safetensors.index.json').read_text())['metadata']['total_size']}
adapter = ROOT/'adapter'/'adapter_model.safetensors'
try:
    from safetensors import safe_open
    keys, shapes, dtypes, finite, params = [], {}, {}, True, 0
    with safe_open(str(adapter), framework='pt', device='cpu') as sf:
        for key in sf.keys():
            tensor = sf.get_tensor(key); keys.append(key); shapes[key] = list(tensor.shape); dtypes[key] = str(tensor.dtype); finite = finite and bool(torch.isfinite(tensor).all()); params += tensor.numel()
    res['adapter_tensors'] = {'count':len(keys),'keys':keys,'shapes':shapes,'dtypes':dtypes,'all_finite':finite,'parameter_count':params,'sha256':sha(adapter)['sha256']}
except Exception as exc:
    res['adapter_tensors_error'] = repr(exc)
head = torch.load(ROOT/'head.pt',map_location='cpu',weights_only=True); weight = head['head_state_dict']['weight']
res['head'] = {'metadata':{key:head[key] for key in ['hidden_size','model_name','architecture','prompt_version']},'shape':list(weight.shape),'dtype':str(weight.dtype),'all_finite':bool(torch.isfinite(weight).all()),'parameter_count':weight.numel(),'sha256':sha(ROOT/'head.pt')['sha256']}
request = ROOT/'example_request.json'; res['request'] = {'path':str(request),**sha(request),'candidate_ids':json.loads(request.read_text())['candidate_ids']}
res['runtime'] = {'python':sys.executable,'python_version':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),'visible_devices':os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),'packages':{}}
for module in ['torch','torch_npu','transformers','accelerate','peft','safetensors','huggingface_hub','tokenizers','scipy','numpy']:
    try:
        mod = __import__(module); res['runtime']['packages'][module] = {'version':getattr(mod,'__version__','unknown'),'file':getattr(mod,'__file__','unknown')}
    except Exception as exc: res['runtime']['packages'][module] = {'error':repr(exc)}
(OUT/'model_manifest.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'package_revision':PACKAGE_REV,'base_revision':BASE_REV,'layers':tc['num_hidden_layers'],'hidden_size':tc['hidden_size'],'base_weight_bytes':res['base_config']['total_weight_bytes'],'adapter_params':res.get('adapter_tensors',{}).get('parameter_count'),'head_shape':res['head']['shape']},ensure_ascii=False,indent=2))
