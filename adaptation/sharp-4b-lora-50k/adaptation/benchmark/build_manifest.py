import hashlib,json,platform,subprocess,sys,os
from pathlib import Path
import torch
PKG=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256(); n=0
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b); n+=len(b)
 return {'sha256':h.hexdigest(),'bytes':n}
files=['README.md','decision_config.json','release_metadata.json','qwen_decision.py','head.pt','qa_examples.json','example_request.json','adapter/adapter_config.json','adapter/adapter_model.safetensors','qwen3.5-4b-base/config.json','qwen3.5-4b-base/model.safetensors.index.json','qwen3.5-4b-base/tokenizer.json','qwen3.5-4b-base/tokenizer_config.json']
for n in ['model.safetensors-00001-of-00002.safetensors','model.safetensors-00002-of-00002.safetensors']:
 files.append('qwen3.5-4b-base/'+n)
res={'package_revision':'6bfb141158ec46103a36ec1392ece592d571e157','package_model':'ya9919/sharp-4b-lora-50k','base_model':'Qwen/Qwen3.5-4B-Base','base_revision':'1001bb4d826a52d1f399e183466143f4da7b741b','method':'lora','files':{f:sha(PKG/f) for f in files},'adapter_config':json.loads((PKG/'adapter/adapter_config.json').read_text()),'request_sha256':sha(PKG/'example_request.json')['sha256']}
try:
 from safetensors import safe_open
 p=PKG/'adapter/adapter_model.safetensors'; keys=[]; dtypes={}; shapes={}; finite=True
 with safe_open(str(p),framework='pt',device='cpu') as sf:
  for k in sf.keys():
   t=sf.get_tensor(k); keys.append(k); shapes[k]=list(t.shape); dtypes[k]=str(t.dtype); finite=finite and bool(torch.isfinite(t).all())
 res['adapter_tensors']={'count':len(keys),'keys':keys,'shapes':shapes,'dtypes':dtypes,'all_finite':finite,'parameter_count':sum(int(torch.tensor(shapes[k]).prod()) for k in shapes)}
except Exception as e: res['adapter_tensors_error']=repr(e)
saved=torch.load(PKG/'head.pt',map_location='cpu',weights_only=True); w=saved['head_state_dict']['weight']; res['head']={'metadata':{k:saved[k] for k in ['hidden_size','model_name','architecture','prompt_version']},'shape':list(w.shape),'dtype':str(w.dtype),'all_finite':bool(torch.isfinite(w).all()),'parameter_count':w.numel()}
res['runtime']={'python':sys.executable,'python_version':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),'visible_devices':os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),'packages':{}}
for mod in ['torch','torch_npu','transformers','accelerate','peft','safetensors','huggingface_hub','tokenizers']:
 try:
  m=__import__(mod); res['runtime']['packages'][mod]={'version':getattr(m,'__version__','unknown'),'file':getattr(m,'__file__','unknown')}
 except Exception as e: res['runtime']['packages'][mod]={'error':repr(e)}
(OUT/'model_manifest.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(res,ensure_ascii=False,indent=2))
