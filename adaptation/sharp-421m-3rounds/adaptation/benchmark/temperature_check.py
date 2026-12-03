import json,sys,warnings
from pathlib import Path
P=Path(__file__).resolve().parents[2]; ROOT=P.parent.parent; sys.path.insert(0,str(ROOT/'src/laya'))
import torch
warnings.simplefilter('always')
from laya.agent import Agent
with warnings.catch_warnings(record=True) as ws:
 a=Agent(str(P),device='cpu',compile=False,fast=False)
out={'raw_temperature':a.temperature_raw,'raw_temperature_by_options':a.temperature_by_options_raw,'effective_temperature':a.temperature,'effective_temperature_by_options':a.temperature_by_options,'clamp_range':[0.5,5.0],'warnings':[str(w.message) for w in ws],'runtime':'laya.agent.Agent','checkpoint':str(P/'rl_agent_config.json')}
(P/'adaptation/benchmark/temperature_check.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)); print(json.dumps(out,ensure_ascii=False,indent=2))
