#!/usr/bin/env python3
import hashlib,json,platform,subprocess,sys,time
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[2]; PROJECT=PACKAGE.parent.parent
REV='fa5e89a1de123ae8e064bdc836eecd6d7b631fc5'; MODEL='ya9919/sharp-421m-3rounds'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()
def cmd(*a):
 try:return subprocess.run(a,text=True,capture_output=True,timeout=30,check=False).stdout
 except Exception as e:return repr(e)
rels=['model.safetensors','rl_agent_config.json','encoder/config.json','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json','README.md','qa_examples.json','example_request.json','requirements.txt']
files={r:{'bytes':(PACKAGE/r).stat().st_size,'sha256':sha(PACKAGE/r)} for r in rels}
manifest={'model_id':MODEL,'revision':REV,'source':'https://hf-mirror.com/'+MODEL,'source_huggingface':'https://huggingface.co/'+MODEL,'files':files,'configuration':json.loads((PACKAGE/'rl_agent_config.json').read_text()),'encoder_config':json.loads((PACKAGE/'encoder/config.json').read_text()),'request_source':'models/sharp-421m-3rounds/example_request.json','request_sha256':files['example_request.json']['sha256'],'training_identity':{'rounds':3,'model_name':json.loads((PACKAGE/'rl_agent_config.json').read_text()).get('model_name'),'model_card_marker':'FinL three-round comparator / native PyTorch','not_six_rounds':True}}
(PACKAGE/'adaptation/benchmark/model_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
# strict state validation and metadata
sys.path.insert(0,str(PROJECT/'src'/'laya'))
import torch
from safetensors import safe_open
wp=PACKAGE/'model.safetensors'
with safe_open(str(wp),framework='pt',device='cpu') as f:
 keys=list(f.keys()); elems=0; dtypes={}; finite=True
 for k in keys:
  t=f.get_tensor(k); elems+=t.numel(); dtypes[str(t.dtype)]=dtypes.get(str(t.dtype),0)+t.numel(); finite=finite and bool(torch.isfinite(t).all())
from laya.agent import Agent
agent=Agent(str(PACKAGE),device='cpu',compile=False,fast=False)
mk=set(agent.model.state_dict().keys()); wk=set(keys)
validation={'model':MODEL,'revision':REV,'weights_path':str(wp),'sha256':sha(wp),'tensor_count':len(keys),'parameter_elements':elems,'storage_dtype_counts':dtypes,'all_storage_finite':finite,'model_state_keys':len(mk),'missing_keys':sorted(mk-wk),'unexpected_keys':sorted(wk-mk),'strict_load':'passed (Laya Agent strict=True)','loaded_parameter_devices':sorted({str(p.device) for p in agent.model.parameters()}),'loaded_parameter_dtype':str(next(agent.model.parameters()).dtype)}
(PACKAGE/'adaptation/benchmark/model_load_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2))
env={'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'torch':torch.__version__}
try:
 import torch_npu; env['torch_npu']=getattr(torch_npu,'__version__','unknown'); env['npu_count']=torch.npu.device_count(); env['npu_name']=torch.npu.get_device_name(0)
except Exception as e: env['torch_npu_error']=repr(e)
env['cann_install_info']=cmd('bash','-lc','cat /usr/local/Ascend/cann-9.1.0/aarch64-linux/ascend_toolkit_install.info 2>/dev/null || true'); env['npu_smi']=cmd('npu-smi','info'); env['ps']=cmd('ps','-eo','user,pid,ppid,etime,%cpu,%mem,cmd'); env['df']=cmd('df','-h',str(PROJECT))
(PACKAGE/'adaptation/benchmark/environment.json').write_text(json.dumps(env,ensure_ascii=False,indent=2)); (PACKAGE/'adaptation/benchmark/resource_start.txt').write_text(env['npu_smi']+'\n--- ps ---\n'+env['ps']+'\n--- df ---\n'+env['df'])
print(json.dumps({'sha256':validation['sha256'],'tensor_count':len(keys),'parameter_elements':elems,'missing':len(validation['missing_keys']),'unexpected':len(validation['unexpected_keys']),'finite':finite},ensure_ascii=False))
