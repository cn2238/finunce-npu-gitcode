import hashlib,json,torch
from pathlib import Path
root=Path(__file__).resolve().parents[2]; base=root/'qwen3.5-4b-base'; pkg=root
files=['README.md','decision_config.json','release_metadata.json','qwen_decision.py','head.pt','qa_examples.json','example_request.json']
files += ['config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','model.safetensors-00001-of-00002.safetensors','model.safetensors-00002-of-00002.safetensors']
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
h=torch.load(pkg/'head.pt',map_location='cpu',weights_only=True)
idx=json.loads((base/'model.safetensors.index.json').read_text())
manifest={'sharp_package_revision':'2cbe4fb9231da78d1b9ae3c71a4c52add2b9b6f8','base_revision':'1001bb4d826a52d1f399e183466143f4da7b741b','base_model':'Qwen/Qwen3.5-4B-Base','method':'head_only','protocol':json.loads((pkg/'decision_config.json').read_text()),'head_hidden_size':h['hidden_size'],'head_weight_shape':list(h['head_state_dict']['weight'].shape),'head_weight_dtype':str(h['head_state_dict']['weight'].dtype),'head_parameter_count':sum(v.numel() for v in h['head_state_dict'].values() if hasattr(v,'numel')),'base_index_weight_tensors':len(idx['weight_map']),'base_index_shard_files':sorted(set(idx['weight_map'].values())),'base_index_total_size':sum((base/f).stat().st_size for f in set(idx['weight_map'].values())),'files':{str(p.relative_to(root)): {'sha256':sha(p),'bytes':p.stat().st_size} for p in [pkg/f for f in files[:7]]+[base/f for f in files[7:]] if p.exists()}}
(Path(__file__).with_name('model_manifest.json')).write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(manifest,ensure_ascii=False,indent=2))
