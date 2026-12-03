import json,os,platform,subprocess,sys
from pathlib import Path
out=Path(__file__).with_name('environment.json')
def ver(name):
 try:
  m=__import__(name); return {'version':getattr(m,'__version__','unknown'),'file':getattr(m,'__file__','unknown')}
 except Exception as e:return {'error':repr(e)}
data={'python':sys.executable,'python_version':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),'env':{k:os.environ.get(k) for k in ['ASCEND_HOME_PATH','ASCEND_TOOLKIT_HOME','ASCEND_TOOLKIT_LATEST_HOME','ASCEND_OPP_PATH','ASCEND_RT_VISIBLE_DEVICES','PYTHONPATH','LD_LIBRARY_PATH']},'packages':{x:ver(x) for x in ['torch','torch_npu','transformers','huggingface_hub','safetensors','accelerate','peft','numpy','tokenizers','psutil']}}
for cmd,key in [('npu-smi info','npu_smi_info'),('ps -eo user,pid,ppid,stat,etime,cmd --sort=-%cpu','processes'),('free -h','memory'),('df -h /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu','df')]:
 try:data[key]=subprocess.run(cmd,shell=True,text=True,capture_output=True,timeout=30).stdout
 except Exception as e:data[key]=repr(e)
out.write_text(json.dumps(data,ensure_ascii=False,indent=2))
