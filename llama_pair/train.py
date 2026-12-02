"""Full-parameter FP32 Adam/AdamW (FSDP) and global-batch MeZO optimizers."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, FullStateDictConfig, StateDictType

from raven_mezo.data import collate, fingerprint, indices_for_step, load_rows
from raven_mezo.estimators import directions, mezo_sgd_update, probes, seed_for, sum_across_ranks
from raven_mezo.train import lr_at
from .model import PairModel, SOURCES, wrap_fsdp, checkpoint_blocks
from .zo_optimizer import make_zo_optimizer


def make_fo_optimizer(model, kind, lr):
    cls={'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}[kind]
    return cls(model.parameters(),lr=lr,betas=(.9,.999),eps=1e-8,weight_decay=0,foreach=False)


def fo_batch(model,batches,optimizer,world=1):
    optimizer.zero_grad(set_to_none=True)
    device=batches[0]['ids'].device
    count=torch.tensor(sum(int((b['labels']!=-100).sum()) for b in batches),device=device,dtype=torch.int64)
    sum_across_ranks(count)
    total=torch.zeros((),device=device,dtype=torch.float64)
    for b in batches:
        loss=model(b['ids'],b['seeds'],b['lengths'],b['labels'])/count
        (loss*world).backward()  # FSDP averages across ranks; objective is the global token mean.
        total+=loss.detach().double()
    sum_across_ranks(total)
    norm=model.clip_grad_norm_(float('inf')) if isinstance(model,FSDP) else torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'))
    if not torch.isfinite(norm) or not torch.isfinite(total):
        raise FloatingPointError('Non-finite full-FO objective/gradient')
    optimizer.step()
    return dict(loss=float(total),loss_kind='unperturbed',grad_norm=float(norm),target_tokens=int(count))


@torch.no_grad()
def mezo_batch(model,batches,step,lr,zo_seed=12345,epsilon=1e-3,optimizer=None):
    params=list(model.parameters())
    count=sum(int((b['labels']!=-100).sum()) for b in batches)
    if count<=0:
        raise ValueError('No answer tokens')
    seed=seed_for(zo_seed,step)
    def objective():
        total=torch.zeros((),device=params[0].device,dtype=torch.float64)
        for b in batches:
            total+=model(b['ids'],b['seeds'],b['lengths'],b['labels']).double()/count
        return total
    # One positive/negative perturbation pair for the entire optimizer batch.
    with probes(params,seed,epsilon) as minus:
        plus=objective()
        minus()
        negative=objective()
    coefficient=(plus-negative)/(2*epsilon)
    if not torch.isfinite(coefficient) or not torch.isfinite(plus+negative):
        raise FloatingPointError('Non-finite MeZO objective/coefficient')
    z2=sum(float(z.square().sum()) for z in directions(params,seed))
    grad_norm=abs(float(coefficient))*math.sqrt(z2)
    if not math.isfinite(grad_norm):
        raise FloatingPointError('Non-finite MeZO norm')
    info=dict(loss=float((plus+negative)/2),loss_kind='probe_mean',grad_norm=grad_norm,
              target_tokens=count,zo_plus_loss=float(plus),zo_minus_loss=float(negative),
              zo_coefficient=float(coefficient),zo_direction_seed=seed)
    if optimizer is None:
        mezo_sgd_update(model,info,lr)
    else:
        optimizer.step_seed(info['zo_coefficient'],seed,lr)
    return info


@torch.no_grad()
def validate(model,rows,pad_id,rank,world,device):
    model.eval()
    totals=torch.zeros(2,device=device,dtype=torch.float64)
    # Equal forward counts keep FSDP collectives aligned even for a partial last round.
    for i in range(rank,math.ceil(len(rows)/world)*world,world):
        b=collate([rows[i if i<len(rows) else 0]],device,pad_id,98412)
        loss=model(b['ids'],b['seeds'],b['lengths'],b['labels'])
        if i<len(rows):
            totals[0]+=loss.double()
            totals[1]+=(b['labels']!=-100).sum()
    sum_across_ranks(totals)
    model.train()
    return dict(loss=float(totals[0]/totals[1]),target_tokens=int(totals[1]),examples=len(rows))


def save(root,model,optimizer,config,step,rank,world):
    target=root/f'step_{step:06d}'
    target.mkdir(parents=True,exist_ok=True)
    if isinstance(model,FSDP):
        with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,
                                 FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
            state=model.state_dict()
    else:
        state=model.state_dict()
    if rank==0:
        temp=target/'model.tmp'
        torch.save(dict(model=state,config=config,completed_steps=step),temp)
        temp.replace(target/'model.pt')
    del state
    if optimizer is not None:
        temp=target/f'optimizer_rank{rank:03d}.tmp'
        torch.save(optimizer.state_dict(),temp)
        temp.replace(target/f'optimizer_rank{rank:03d}.pt')
    if world>1:
        dist.barrier()
    if rank==0:
        (target/'complete.json').write_text(json.dumps(dict(completed_steps=step,world_size=world,optimizer=optimizer is not None))+'\n')
        (root/'latest.txt').write_text(target.name+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--family',choices=('dense','recurrent'),required=True)
    p.add_argument('--mode',choices=('full','mezo'),required=True)
    p.add_argument('--model-dir',required=True)
    p.add_argument('--data-dir',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--resume')
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--optimizer',choices=('adam','adamw','sgd'))
    p.add_argument('--momentum',type=float,default=0.)
    p.add_argument('--activation-checkpointing',action='store_true')
    p.add_argument('--epochs',type=float,default=3)
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--epsilon',type=float,default=1e-3)
    p.add_argument('--warmup-fraction',type=float,default=0.03)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--state-seed',type=int,default=23817)
    p.add_argument('--zo-seed',type=int,default=12345)
    p.add_argument('--eval-every',type=int,default=436)
    p.add_argument('--save-every',type=int,default=436)
    args=p.parse_args()
    args.optimizer=args.optimizer or ('adamw' if args.mode=='full' else 'sgd')
    if not 0<=args.momentum<1 or (args.optimizer in ('adam','adamw') and args.momentum!=0) or (args.mode=='full' and args.optimizer not in ('adam','adamw')) or (args.mode=='mezo' and args.optimizer=='adam') or (args.mode=='mezo' and args.activation_checkpointing):
        raise ValueError('Unsupported optimizer/momentum combination')
    if args.lr<=0 or not math.isfinite(args.lr) or args.epsilon<=0 or not math.isfinite(args.epsilon) or args.epochs<=0 or args.steps<0 or args.batch_size<1:
        raise ValueError('Invalid hyperparameters')
    if not 0<=args.warmup_fraction<1 or args.eval_every<0 or args.save_every<0:
        raise ValueError('Invalid schedule')
    rank,world,local=(int(os.environ.get(k,d)) for k,d in [('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')])
    if args.batch_size%world or (args.mode=='mezo' and world!=1):
        raise ValueError('MeZO uses one GPU; global batch must divide world size')
    device=torch.device(f'cuda:{local}')
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if world>1:
        dist.init_process_group('nccl')
    root=Path(args.output)
    if root.exists() and any(root.iterdir()) and not args.resume:
        raise ValueError('Output exists; use explicit --resume or a fresh directory')
    root.mkdir(parents=True,exist_ok=True)
    data=Path(args.data_dir)
    manifest=json.loads((data/'manifest.json').read_text())
    train,dev=(load_rows(data/f'{s}.jsonl') for s in ('train','dev'))
    steps=args.steps or math.ceil(args.epochs*len(train)/args.batch_size)
    config=dict(vars(args),world_size=world,total_steps=steps,dtype='float32',tf32=False,
                source={k:v for k,v in SOURCES[args.family].items() if k!='files'},
                data_sha256=fingerprint(data),
                adamw_betas=[0.9,0.999],adamw_epsilon=1e-8,weight_decay=0,clip=0,
                loops=4 if args.family=='recurrent' else 1,intermediate_supervision=False,
                direction_scope='global_optimizer_batch',micro_batch_size=1,
                fo_sharding='fsdp_full_shard' if world>1 else 'none')
    if args.optimizer=='adam':
        config['adam_betas']=config.pop('adamw_betas')
        config['adam_epsilon']=config.pop('adamw_epsilon')
    torch.manual_seed(args.seed)
    model=PairModel.load(args.family,args.model_dir)
    completed=0
    if args.resume:
        checkpoint=Path(args.resume)
        if not (checkpoint/'complete.json').exists():
            raise ValueError('Checkpoint is incomplete')
        saved=torch.load(checkpoint/'model.pt',map_location='cpu',weights_only=False)
        ignored={'resume','output','model_dir','data_dir','eval_every','save_every'}
        previous_config=dict(saved['config'])
        previous_config.setdefault('momentum',0.)
        previous_config.setdefault('activation_checkpointing',False)
        differences=[k for k,v in config.items() if k not in ignored and previous_config.get(k)!=v]
        if differences:
            raise ValueError(f'Resume changes configuration: {differences}')
        model.load_state_dict(saved['model'],strict=True)
        completed=saved['completed_steps']
        del saved
    model=wrap_fsdp(model,device) if world>1 else model.to(device)
    if args.activation_checkpointing:
        checkpoint_blocks(model)
    model.train()
    optimizer=make_fo_optimizer(model,args.optimizer,args.lr) if args.mode=='full' else make_zo_optimizer(model,args.optimizer,args.momentum,args.lr)
    if args.resume and optimizer is not None:
        optimizer.load_state_dict(torch.load(Path(args.resume)/f'optimizer_rank{rank:03d}.pt',map_location='cpu',weights_only=False))
    if rank==0:
        (root/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    stop=[False]
    def request_stop(*_):
        stop[0]=True
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    def record(row):
        if rank==0:
            with (root/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(row,allow_nan=False),flush=True)
    if args.eval_every and completed==0:
        record(dict(event='eval',step=0,**validate(model,dev,manifest['pad_id'],rank,world,device)))
    for step in range(completed,steps):
        indices=indices_for_step(len(train),args.batch_size,args.seed,step)[rank::world]
        batches=[collate([train[i]],device,manifest['pad_id'],args.state_seed,step) for i in indices]
        lr=lr_at(step,steps,args.lr,args.warmup_fraction)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        if args.mode=='full':
            optimizer.param_groups[0]['lr']=lr
            metrics=fo_batch(model,batches,optimizer,world)
        else:
            metrics=mezo_batch(model,batches,step,lr,args.zo_seed,args.epsilon,optimizer)
        torch.cuda.synchronize()
        elapsed=time.monotonic()-started
        peak=torch.tensor(torch.cuda.max_memory_allocated(),device=device,dtype=torch.int64)
        if world>1:
            dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        completed=step+1
        record(dict(event='train',step=completed,lr=lr,seconds=elapsed,peak_memory_bytes=int(peak),**metrics))
        stopping=torch.tensor(int(stop[0]),device=device)
        sum_across_ranks(stopping)
        if args.eval_every and not stopping and (completed%args.eval_every==0 or completed==steps):
            record(dict(event='eval',step=completed,**validate(model,dev,manifest['pad_id'],rank,world,device)))
        if stopping or completed==steps or (args.save_every and completed%args.save_every==0):
            save(root,model,optimizer,config,completed,rank,world)
        if stopping:
            record(dict(event='paused',step=completed))
            break
    if world>1:
        # Checkpoint gathering can leave most spare memory in the CUDA cache.
        # NCCL shutdown may need a fresh allocation outside that cache.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        dist.barrier()
        dist.destroy_process_group()


if __name__=='__main__':
    main()
