"""Test FSDP shared-layer gradients/resume, or actual-model peak memory before training."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,FullStateDictConfig,StateDictType

from raven_mezo.data import collate,load_rows
from .model import PairModel,wrap_fsdp
from .train import fo_batch,mezo_batch,save


def full_state(model):
    with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=False,rank0_only=False)):
        return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def tiny_test(rank,world,device,root):
    from .tests.test_pair import toy
    rows=[dict(id=i,ids=[1,3+i,4,5][:4-i%2],labels=[-100,4,5,2][:4-i%2]) for i in range(4)]
    results=[]
    for family in ('dense','recurrent'):
        base=toy(family)
        reference=copy.deepcopy(base).to(device)
        ref_opt=torch.optim.AdamW(reference.parameters(),lr=1e-4,weight_decay=0,foreach=False)
        model=wrap_fsdp(base,device)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0,foreach=False)
        metrics=[]
        for step in range(3):
            global_batches=[collate([r],device,0,23817,step) for r in rows]
            local_batches=global_batches[rank::world]
            ref_opt.zero_grad(set_to_none=True)
            count=sum(int((b['labels']!=-100).sum()) for b in global_batches)
            for b in global_batches:
                (reference(b['ids'],b['seeds'],b['lengths'],b['labels'])/count).backward()
            ref_norm=float(torch.nn.utils.clip_grad_norm_(reference.parameters(),float('inf')))
            ref_opt.step()
            result=fo_batch(model,local_batches,opt,world)
            assert abs(result['grad_norm']-ref_norm)<2e-4*max(1.,ref_norm),(result,ref_norm)
            current=full_state(model)
            for key,value in reference.state_dict().items():
                torch.testing.assert_close(current[key],value.detach().cpu(),rtol=3e-4,atol=3e-6)
            metrics.append(result)
            if step==1:
                save(root/family,model,opt,{'tiny':True},2,rank,world)
        expected=full_state(model)
        del model,opt,reference,ref_opt
        gc.collect()
        torch.cuda.empty_cache()
        restored=toy(family)
        cp=root/family/'step_000002'
        restored.load_state_dict(torch.load(cp/'model.pt',map_location='cpu',weights_only=False)['model'])
        restored=wrap_fsdp(restored,device)
        opt=torch.optim.AdamW(restored.parameters(),lr=1e-4,weight_decay=0,foreach=False)
        opt.load_state_dict(torch.load(cp/f'optimizer_rank{rank:03d}.pt',map_location='cpu',weights_only=False))
        local_batches=[collate([r],device,0,23817,2) for r in rows[rank::world]]
        fo_batch(restored,local_batches,opt,world)
        actual=full_state(restored)
        for key in expected:
            torch.testing.assert_close(actual[key],expected[key],rtol=1e-5,atol=1e-7)
        results.append(dict(family=family,status='passed',steps=metrics))
        del restored,opt
        gc.collect()
        torch.cuda.empty_cache()
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tiny',action='store_true')
    p.add_argument('--family',choices=('dense','recurrent'))
    p.add_argument('--mode',choices=('full','mezo'))
    p.add_argument('--model-dir')
    p.add_argument('--data-dir')
    p.add_argument('--output',required=True)
    args=p.parse_args()
    rank,world,local=(int(os.environ.get(k,d)) for k,d in [('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')])
    device=torch.device(f'cuda:{local}')
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if world>1:
        dist.init_process_group('nccl')
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    if args.tiny:
        if world!=2:
            raise ValueError('Tiny FSDP check requires two ranks')
        results=tiny_test(rank,world,device,root)
    else:
        if not all([args.family,args.mode,args.model_dir,args.data_dir]):
            raise ValueError('Actual acceptance needs model/data/mode')
        if (args.mode=='full' and world!=2) or (args.mode=='mezo' and world!=1):
            raise ValueError('Full FO requires 2 GPUs; MeZO requires 1')
        data=Path(args.data_dir)
        manifest=json.loads((data/'manifest.json').read_text())
        row=max(load_rows(data/'train.jsonl'),key=lambda r:len(r['ids']))
        model=PairModel.load(args.family,args.model_dir)
        model=wrap_fsdp(model,device) if world>1 else model.to(device)
        model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0,foreach=False) if args.mode=='full' else None
        results=[]
        for step in range(2):
            batches=[collate([row],device,manifest['pad_id'],23817,step) for _ in range(16//world)]
            torch.cuda.reset_peak_memory_stats()
            started=time.monotonic()
            metrics=fo_batch(model,batches,opt,world) if opt else mezo_batch(model,batches,step,1e-5)
            torch.cuda.synchronize()
            peak=torch.tensor(torch.cuda.max_memory_allocated(),device=device,dtype=torch.int64)
            if world>1:
                dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            results.append(dict(step=step+1,seconds=time.monotonic()-started,
                                longest_tokens=len(row['ids']),peak_allocated_gib=int(peak)/2**30,**metrics))
            if rank==0:
                print(json.dumps(results[-1]),flush=True)
    if rank==0:
        (root/'passed.json').write_text(json.dumps(dict(status='passed',results=results),indent=2)+'\n')
        print('Acceptance passed.',flush=True)
    if world>1:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
