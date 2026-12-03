import json,os,platform,subprocess,sys
from pathlib import Path
out=Path(__file__).with_name('environment.json')
def ver(name):
 try:
  m=__import__(name); return getattr(m,'__version__','unknown')
 except Exception as e:return f'error:{type(e).__name__}:{e}'
data={'utc_command': 'capture_environment.py','python':sys.executable,'python_version':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),'env':{k:os.environ.get(k) for k in ['ASCEND_HOME_PATH','ASCEND_TOOLKIT_HOME','ASCEND_TOOLKIT_LATEST_HOME','ASCEND_OPP_PATH','ASCEND_RT_VISIBLE_DEVICES','PYTHONPATH','LD_LIBRARY_PATH']},'packages':{x:ver(x) for x in ['torch','torch_npu','transformers','huggingface_hub','safetensors','accelerate','numpy','scipy','tokenizers','psutil','decorator']},'npu_device_count':None}
try:
 import torch,torch_npu
 data['npu_device_count']=torch.npu.device_count(); data['npu_devices']=[str(torch.npu.get_device_properties(i)) for i in range(torch.npu.device_count())]
except Exception as e:data['npu_error']=repr(e)
for cmd,key in [('npu-smi info','npu_smi_info'),('df -h /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu','df')]:
 try:data[key]=subprocess.run(cmd,shell=True,text=True,capture_output=True,timeout=30).stdout
 except Exception as e:data[key]=repr(e)
out.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
