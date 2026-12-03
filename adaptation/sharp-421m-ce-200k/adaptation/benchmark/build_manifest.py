#!/usr/bin/env python3
import hashlib,json,platform,subprocess,sys,time,os
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[2]; PROJECT=PACKAGE.parent.parent
def sha(p):
 h=hashlib.sha256();
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()
def cmd(*a):
 try:return subprocess.run(a,text=True,capture_output=True,timeout=30,check=False).stdout
 except Exception as e:return repr(e)
files={}
for rel in ['model.safetensors','rl_agent_config.json','encoder/config.json','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json','README.md','release_metadata.json','qa_examples.json','example_request.json']:
 p=PACKAGE/rel; files[rel]={'bytes':p.stat().st_size,'sha256':sha(p)}
manifest={'model_id':'ya9919/sharp-421m-ce-200k','revision':'cac34f4da673f83ffd146ff30df605b27637a6f4','legacy_release_model_id':json.loads((PACKAGE/'release_metadata.json').read_text())['model_id'],'source':'https://hf-mirror.com/ya9919/sharp-421m-ce-200k','source_huggingface':'https://huggingface.co/ya9919/sharp-421m-ce-200k','files':files,'configuration':json.loads((PACKAGE/'rl_agent_config.json').read_text()),'encoder_config':json.loads((PACKAGE/'encoder/config.json').read_text()),'request_source':'models/sharp-421m-rlcd-200k/example_request.json copied unchanged because target repository has no example_request.json; reused for cross-model protocol comparability','request_sha256':files['example_request.json']['sha256'],'checkpoint_comparison':{'sft_200k_model_sha256':sha(PROJECT/'models/sharp-421m-sft-200k/model.safetensors'),'same_model_safetensors':sha(PACKAGE/'model.safetensors')==sha(PROJECT/'models/sharp-421m-sft-200k/model.safetensors')}}
(PACKAGE/'adaptation/benchmark/model_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
env={'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'torch':__import__('torch').__version__}
try:
 import torch_npu; env['torch_npu']=getattr(torch_npu,'__version__','unknown'); env['npu_count']=__import__('torch').npu.device_count(); env['npu_name']=__import__('torch').npu.get_device_name(0)
except Exception as e: env['torch_npu_error']=repr(e)
env['cann_install_info']=cmd('bash','-lc','cat /usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info /usr/local/Ascend/cann-9.1.0/aarch64-linux/ascend_toolkit_install.info 2>/dev/null || true')
env['npu_smi']=cmd('npu-smi','info'); env['ps']=cmd('ps','-eo','user,pid,ppid,etime,%cpu,%mem,cmd'); env['df']=cmd('df','-h',str(PROJECT))
(PACKAGE/'adaptation/benchmark/environment.json').write_text(json.dumps(env,ensure_ascii=False,indent=2))
(PACKAGE/'adaptation/benchmark/resource_start.txt').write_text(env['npu_smi']+'\n--- ps ---\n'+env['ps']+'\n--- df ---\n'+env['df'])
