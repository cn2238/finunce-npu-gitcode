#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,platform,os,sys
from pathlib import Path
import torch
PKG=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
REV='b193be50a410cf63cf606a8e5c3281057cce9d09'; BASE_REV='1001bb4d826a52d1f399e183466143f4da7b741b'
def sha(p):
 h=hashlib.sha256(); n=0
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b); n+=len(b)
 return {'sha256':h.hexdigest(),'bytes':n}
files=['README.md','Model_Card_EN.md','Model_Card_ZH.md','decision_config.json','release_metadata.json','qwen_decision.py','head.pt','qa_examples.json','example_request.json','adapter/adapter_config.json','adapter/adapter_model.safetensors']
base=PKG/'qwen3.5-4b-base'
for f in ['config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','merges.txt','vocab.json']:
 files.append('qwen3.5-4b-base/'+f)
for n in ['model.safetensors-00001-of-00002.safetensors','model.safetensors-00002-of-00002.safetensors']:
 files.append('qwen3.5-4b-base/'+n)
res={'package_model':'ya9919/sharp-4b','package_revision':REV,'base_model':'Qwen/Qwen3.5-4B-Base','base_revision':BASE_REV,'method':'lora','files':{f:sha(PKG/f) for f in files},'adapter_config':json.loads((PKG/'adapter/adapter_config.json').read_text()),'request_sha256':sha(PKG/'example_request.json')['sha256'],'package_release_metadata':json.loads((PKG/'release_metadata.json').read_text())}
try:
 from safetensors import safe_open
 p=PKG/'adapter/adapter_model.safetensors'; keys=[]; dtypes={}; shapes={}; finite=True; params=0
 with safe_open(str(p),framework='pt',device='cpu') as sf:
  for k in sf.keys():
   t=sf.get_tensor(k); keys.append(k); shapes[k]=list(t.shape); dtypes[k]=str(t.dtype); finite=finite and bool(torch.isfinite(t).all()); params += t.numel()
 res['adapter_tensors']={'count':len(keys),'keys':keys,'shapes':shapes,'dtypes':dtypes,'all_finite':finite,'parameter_count':params}
except Exception as e: res['adapter_tensors_error']=repr(e)
saved=torch.load(PKG/'head.pt',map_location='cpu',weights_only=True); w=saved['head_state_dict']['weight']; res['head']={'metadata':{k:saved[k] for k in ['hidden_size','model_name','architecture','prompt_version']},'shape':list(w.shape),'dtype':str(w.dtype),'all_finite':bool(torch.isfinite(w).all()),'parameter_count':w.numel()}
# Compare current package against the prior 50k package, preserving evidence without conflating identity.
prior=PKG.parent/'sharp-4b-lora-50k'
def cmp_file(a,b):
 return {'same_bytes':sha(a)['sha256']==sha(b)['sha256'],'current':sha(a),'prior':sha(b)}
res['comparison_with_lora_50k']={}
for rel in ['head.pt','adapter/adapter_model.safetensors','decision_config.json','adapter/adapter_config.json']:
 res['comparison_with_lora_50k'][rel]=cmp_file(PKG/rel,prior/rel)
res['runtime']={'python':sys.executable,'python_version':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),'visible_devices':os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),'packages':{}}
for mod in ['torch','torch_npu','transformers','accelerate','peft','safetensors','huggingface_hub','tokenizers']:
 try:
  m=__import__(mod); res['runtime']['packages'][mod]={'version':getattr(m,'__version__','unknown'),'file':getattr(m,'__file__','unknown')}
 except Exception as e: res['runtime']['packages'][mod]={'error':repr(e)}
(OUT/'model_manifest.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(res,ensure_ascii=False,indent=2))
