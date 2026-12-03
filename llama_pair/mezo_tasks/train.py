"""FO five epochs / MeZO 20k steps, with checkpoint selection by held-out CE."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import time

import torch
import torch.distributed as dist

from llama_pair.model import SOURCES, wrap_fsdp, checkpoint_blocks
from llama_pair.train import make_fo_optimizer
from llama_pair.sweep import write_json
from raven_mezo.data import fingerprint, load_rows
from raven_mezo.estimators import sum_across_ranks
from .objective import TaskModel, batch, indices, fo_step, zo_step, validate
from .checkpointing import make_io_group,wait_for_io,save_checkpoint,check_resume_config


def config_for(plan,job,world):
    mode=job['mode'];data=plan['datasets'][job['task']]
    return dict(task=job['task'],family=job['family'],mode=mode,lr=job['lr'],
                optimizer='adam' if mode=='full' else 'sgd',batch_size=8 if mode=='full' else 16,
                total_steps=625 if mode=='full' else 20000,eval_every=125 if mode=='full' else 4000,
                schedule='linear' if mode=='full' else 'constant',warmup=0.,epsilon=1e-3,
                clip=1. if mode=='full' else 0.,weight_decay=0.,seed=42,state_seed=23817,zo_seed=12345,
                world_size=world,dtype='float32',tf32=False,loops=4 if job['family']=='recurrent' else 1,
                source={k:v for k,v in SOURCES[job['family']].items() if k!='files'},
                data_sha256=data['sha256'],code_hashes=plan['code_hashes'],task_version=data['version'],
                selection='minimum dev CE among trained evaluation checkpoints; retain best and latest',
                partial_batch='keep final partial batch; restart shuffled epoch',
                initialization='released originals; no previous task fine-tuning')


def prune_checkpoints(root,keep):
    # Only remove this run's complete, obsolete checkpoint directories.
    for p in root.glob('step_[0-9][0-9][0-9][0-9][0-9][0-9]'):
        if p.name not in keep and (p/'complete.json').is_file():shutil.rmtree(p)


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True)
    p.add_argument('--job',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path);a=p.parse_args()
    from .queue import code_hashes
    plan=json.loads((a.study/'plan.json').read_text())
    if code_hashes()!=plan['code_hashes']:raise ValueError('Code differs from fixed plan')
    job=next(j for j in plan['jobs'] if j['id']==a.job)
    rank,world,local=(int(os.environ.get(k,d)) for k,d in [('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')])
    if world!=job['gpu_count'] or (job['mode']=='mezo' and world!=1):raise ValueError('GPU allocation mismatch')
    config=config_for(plan,job,world);data=Path(plan['datasets'][job['task']]['path'])
    if fingerprint(data)!=config['data_sha256']:raise ValueError('Data changed')
    manifest=json.loads((data/'manifest.json').read_text())
    train,dev=(load_rows(data/f'{s}.jsonl') for s in ('train','dev'))
    if len(train)!=1000 or len(dev)!=500:raise ValueError('Expected the fixed 1000/500 split')
    device=torch.device(f'cuda:{local}');torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if world>1:dist.init_process_group('nccl')
    io_group=make_io_group(world)
    root=a.output
    if root.exists() and any(root.iterdir()) and not a.resume:raise ValueError('Explicit resume required')
    root.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(config['seed'])
    model=TaskModel.load(job['family'],Path(plan['base_storage'])/'models'/job['family'])
    completed=0
    selection=dict(best_step=None,best_loss=None,latest_step=0)
    if a.resume:
        stored=torch.load(a.resume/'model.pt',map_location='cpu',weights_only=False)
        marker=json.loads((a.resume/'complete.json').read_text())
        check_resume_config(stored['config'],config,plan.get('resume_code_hashes',[]))
        if stored['completed_steps']!=marker['completed_steps'] or marker['world_size']!=world:
            raise ValueError('Resume config/step mismatch')
        if rank==0:write_json(root/'resume_provenance.json',dict(checkpoint=str(a.resume),step=stored['completed_steps'],
                                                              previous_config=stored['config'],current_config=config))
        model.load_state_dict(stored['model']);completed=stored['completed_steps'];del stored
        selection=json.loads((root/'selection.json').read_text())
        if completed!=selection['latest_step']:raise ValueError('Resume only the last saved step')
    wait_for_io(io_group)
    model=wrap_fsdp(model,device) if world>1 else model.to(device)
    if job['mode']=='full':checkpoint_blocks(model)
    optimizer=make_fo_optimizer(model,'adam',job['lr']) if job['mode']=='full' else None
    if a.resume and optimizer is not None:
        optimizer.load_state_dict(torch.load(a.resume/f'optimizer_rank{rank:03d}.pt',map_location='cpu',weights_only=False))
    if rank==0:write_json(root/'config.json',config)
    wait_for_io(io_group)
    stop=[False]
    def request_stop(*_):stop[0]=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    def record(row):
        if rank==0:
            with (root/'metrics.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(row),flush=True)
    if completed==0:record(dict(event='eval',step=0,**validate(model,job['task'],dev,manifest['pad_id'],device,rank,world)))
    for step in range(completed,config['total_steps']):
        order=indices(len(train),config['batch_size'],config['seed'],step)
        batches=[batch(job['task'],train[i],device,manifest['pad_id'],config['state_seed'],step) for i in order[rank::world]]
        lr=job['lr']*(1-step/config['total_steps']) if job['mode']=='full' else job['lr']
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
        if optimizer is not None:
            model.train();optimizer.param_groups[0]['lr']=lr
            info=fo_step(model,batches,optimizer,world,config['clip'])
        else:
            model.eval();info=zo_step(model,batches,step,lr,config['zo_seed'],config['epsilon'])
        torch.cuda.synchronize();completed=step+1
        peak=torch.tensor(torch.cuda.max_memory_allocated(),device=device)
        if world>1:dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        record(dict(event='train',step=completed,lr=lr,examples=len(order),seconds=time.monotonic()-started,
                    peak_memory_bytes=int(peak),**info))
        stopping=torch.tensor(int(stop[0]),device=device);sum_across_ranks(stopping)
        due=completed%config['eval_every']==0 or completed==config['total_steps']
        if due and not stopping:
            result=validate(model,job['task'],dev,manifest['pad_id'],device,rank,world)
            if not math.isfinite(result['loss']):raise FloatingPointError('Nonfinite dev loss')
            record(dict(event='eval',step=completed,**result))
            if selection['best_loss'] is None or result['loss']<selection['best_loss']:
                selection.update(best_step=completed,best_loss=result['loss'])
        if due or stopping:
            save_checkpoint(root,model,optimizer,config,completed,rank,world,io_group)
            selection['latest_step']=completed
            if rank==0:
                write_json(root/'selection.json',selection)
                keep={f'step_{completed:06d}'}
                if selection['best_step'] is not None:keep.add(f'step_{selection["best_step"]:06d}')
                prune_checkpoints(root,keep)
            wait_for_io(io_group)
        if stopping:record(dict(event='paused',step=completed));break
    if world>1:
        torch.cuda.synchronize();torch.cuda.empty_cache();wait_for_io(io_group)
        dist.destroy_process_group(io_group);dist.destroy_process_group()


if __name__=='__main__':main()
