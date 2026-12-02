"""Run one GPU validation in tmux and record the exact checked code."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from llama_pair.apigen.sweep import code_hashes,write_json,STUDY,BASE,DATA,now
from scripts.hd1_queue import snapshot

p=argparse.ArgumentParser();p.add_argument('--case',required=True,choices=['tiny_adam_checkpoint','dense_full','recurrent_full','dense_mezo','recurrent_mezo']);p.add_argument('--gpus',required=True)
a=p.parse_args();tiny=a.case=='tiny_adam_checkpoint'
family,mode=(None,None) if tiny else a.case.split('_')
name=a.case if tiny else 'acceptance_'+a.case
root=STUDY/'setup'/name;root.mkdir(parents=True,exist_ok=True)
if (root/'passed.json').exists():raise ValueError('Validation already exists')
gpus=list(map(int,a.gpus.split(',')));need=2 if tiny or mode=='full' else 1
if len(gpus)!=need or len(set(gpus))!=need:raise ValueError('GPU allocation mismatch')
state={g['index']:g for g in snapshot()}
if not all(state[g]['idle'] for g in gpus):raise RuntimeError('Validation GPU is not idle')
checked=code_hashes()
cmd=[sys.executable]
if need>1:cmd+=['-m','torch.distributed.run','--standalone',f'--nproc_per_node={need}']
cmd+=['-m','llama_pair.acceptance','--output',str(root),'--optimizer','adam']
if tiny:cmd+=['--tiny','--activation-checkpointing']
else:
    cmd+=['--family',family,'--mode',mode,'--model-dir',str(BASE/'models'/family),'--data-dir',str(DATA)]
    if mode=='full':cmd+=['--activation-checkpointing']
write_json(root/'config.json',dict(time=now(),case=a.case,gpus=gpus,command=cmd,code_hashes=checked))
try:
    with (root/'run.log').open('w') as log:
        subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpus,HF_HUB_OFFLINE='1'),stdout=log,stderr=subprocess.STDOUT,check=True)
    if checked!=code_hashes():raise RuntimeError('Code changed during validation')
    result=json.loads((root/'passed.json').read_text());assert result['status']=='passed'
    result.update(code_hashes=checked,case=a.case,gpus=gpus)
    write_json(root/'passed.json',result)
    (root/'exit_code').write_text('0\n')
except Exception:
    (root/'exit_code').write_text('1\n');raise
