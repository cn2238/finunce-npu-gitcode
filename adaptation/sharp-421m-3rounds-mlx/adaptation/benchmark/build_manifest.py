#!/usr/bin/env python3
from pathlib import Path
import hashlib,json,subprocess
PACKAGE=Path(__file__).resolve().parents[2]
REV='39ab3086ddf9069bc0cc1e06c767bb9cfa18870f'; MODEL='ya9919/sharp-421m-3rounds-mlx'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()
rels=['model.safetensors','mlx_config.json','rl_agent_config.json','encoder/config.json','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json','README.md','qa_examples.json','example_request.json','requirements.txt']
files={r:{'bytes':(PACKAGE/r).stat().st_size,'sha256':sha(PACKAGE/r)} for r in rels}
config=json.loads((PACKAGE/'rl_agent_config.json').read_text()); enc=json.loads((PACKAGE/'encoder/config.json').read_text())
manifest={'model_id':MODEL,'revision':REV,'source':'https://hf-mirror.com/'+MODEL,'files':files,'mlx_config':json.loads((PACKAGE/'mlx_config.json').read_text()),'configuration':config,'encoder_config':enc,'request_sha256':files['example_request.json']['sha256'],'training_identity':{'rounds':3,'model_name':config.get('model_name'),'not_native_or_six_rounds':True}}
B=PACKAGE/'adaptation'/'benchmark'; B.mkdir(parents=True,exist_ok=True); (B/'model_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'model':MODEL,'revision':REV,'weight_sha256':files['model.safetensors']['sha256'],'request_sha256':files['example_request.json']['sha256']},ensure_ascii=False))
