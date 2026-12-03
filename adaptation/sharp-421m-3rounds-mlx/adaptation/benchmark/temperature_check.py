import json,warnings
from pathlib import Path
P=Path(__file__).resolve().parents[2]; import sys; sys.path.insert(0,str(P.parent.parent/'src'/'laya'))
from laya.agent import Agent
with warnings.catch_warnings(record=True) as ws:
 warnings.simplefilter('always'); a=Agent(str(P/'adaptation'/'converted_checkpoint'),device='cpu',compile=False,fast=False)
out={'raw_temperature':a.temperature_raw,'raw_temperature_by_options':a.temperature_by_options_raw,'effective_temperature':a.temperature,'effective_temperature_by_options':a.temperature_by_options,'clamp_range':[0.5,5.0],'warnings':[str(w.message) for w in ws],'runtime':'laya.agent.Agent'}
(P/'adaptation'/'benchmark'/'temperature_check.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(out,ensure_ascii=False,indent=2))
