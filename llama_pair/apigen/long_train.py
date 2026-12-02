"""Constant-LR MeZO run; reuse the audited estimator without changing live sweep code."""
import argparse
import json
import math
from pathlib import Path
import signal
import time

import torch

from llama_pair.model import PairModel, SOURCES
from llama_pair.train import mezo_batch, save, validate
from raven_mezo.data import collate, fingerprint, indices_for_step, load_rows


def make_config(plan, job):
    s=plan['shared']
    return dict(family=job['family'],mode='mezo',optimizer='sgd',momentum=0.,
                lr=job['lr'],epsilon=s['epsilon'],total_steps=s['total_steps'],
                lr_schedule='constant',warmup_fraction=0.,batch_size=s['batch_size'],
                micro_batch_size=1,seed=s['seed'],state_seed=s['state_seed'],zo_seed=s['zo_seed'],
                eval_every=s['eval_every'],checkpoints=s['checkpoints'],
                weight_decay=0.,clip=0.,dtype='float32',tf32=False,world_size=1,
                loops=4 if job['family']=='recurrent' else 1,intermediate_supervision=False,
                direction_scope='global_optimizer_batch',probe_model_mode='eval',
                source={k:v for k,v in SOURCES[job['family']].items() if k!='files'},
                data_sha256=plan['data_sha256'],code_hashes=plan['code_hashes'],
                initialization='released_original',lr_selection='lowest completed validation CE')


def check_config(config):
    if config['lr_schedule']!='constant' or config['optimizer']!='sgd' or config['momentum']!=0:
        raise ValueError('This entry implements constant-LR plain MeZO-SGD only')
    if any(not math.isfinite(config[k]) or config[k]<=0 for k in ('lr','epsilon')):
        raise ValueError('Invalid LR/epsilon')
    if config['total_steps']<1 or config['batch_size']<1 or config['eval_every']<1:
        raise ValueError('Invalid budget/batch/evaluation interval')
    milestones=config['checkpoints']
    if not milestones or milestones!=sorted(set(milestones)) or milestones[-1]!=config['total_steps'] or milestones[0]<1:
        raise ValueError('Invalid checkpoint milestones')


def restore(model,checkpoint,config):
    cp=Path(checkpoint)
    marker=json.loads((cp/'complete.json').read_text())
    stored=torch.load(cp/'model.pt',map_location='cpu',weights_only=False)
    if stored['config']!=config or marker['completed_steps']!=stored['completed_steps']:
        raise ValueError('Checkpoint configuration/step mismatch')
    if not 0<stored['completed_steps']<=config['total_steps']:
        raise ValueError('Checkpoint outside this training budget')
    model.load_state_dict(stored['model'],strict=True)
    return stored['completed_steps']


def run_training(model,train,dev,pad_id,root,config,completed,device,should_stop=lambda:False):
    check_config(config)
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    (root/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    def record(row):
        with (root/'metrics.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    def evaluate(step):
        record(dict(event='eval',step=step,**validate(model,dev,pad_id,0,1,device)))
        model.eval()
    if completed==0:evaluate(0)
    model.eval()
    for step in range(completed,config['total_steps']):
        order=indices_for_step(len(train),config['batch_size'],config['seed'],step)
        batches=[collate([train[i]],device,pad_id,config['state_seed'],step) for i in order]
        if device.type=='cuda':
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        info=mezo_batch(model,batches,step,config['lr'],config['zo_seed'],config['epsilon'])
        if device.type=='cuda':torch.cuda.synchronize()
        completed=step+1
        record(dict(event='train',step=completed,lr=config['lr'],seconds=time.monotonic()-started,
                    peak_memory_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,**info))
        stopping=should_stop()
        if not stopping and (completed%config['eval_every']==0 or completed in config['checkpoints']):
            evaluate(completed)
        if stopping or completed in config['checkpoints']:
            save(root,model,None,config,completed,0,1)
        if stopping:
            record(dict(event='paused',step=completed));return completed
    return completed


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True);p.add_argument('--job',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',type=Path)
    a=p.parse_args()
    from .long_run import code_hashes
    plan=json.loads((a.study/'plan.json').read_text())
    if code_hashes()!=plan['code_hashes']:raise ValueError('Code differs from fixed plan')
    job=next(j for j in plan['jobs'] if j['id']==a.job)
    config=make_config(plan,job);check_config(config)
    data=Path(plan['data_storage'])
    if fingerprint(data)!=config['data_sha256']:raise ValueError('Data differs from fixed plan')
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise ValueError('Output exists; use explicit --resume')
    manifest=json.loads((data/'manifest.json').read_text())
    train,dev=(load_rows(data/f'{s}.jsonl') for s in ('train','dev'))
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(config['seed'])
    model=PairModel.load(job['family'],Path(plan['base_storage'])/'models'/job['family'])
    completed=restore(model,a.resume,config) if a.resume else 0
    model=model.to(device)
    stop=[False]
    def request_stop(*_):stop[0]=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    run_training(model,train,dev,manifest['pad_id'],a.output,config,completed,device,lambda:stop[0])


if __name__=='__main__':main()
