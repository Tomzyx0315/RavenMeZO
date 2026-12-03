"""Queued GPU acceptance: FSDP objective parity, then actual longest-example updates."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,FullStateDictConfig,StateDictType

from llama_pair.model import wrap_fsdp,checkpoint_blocks
from llama_pair.train import make_fo_optimizer
from llama_pair.sweep import write_json
from raven_mezo.data import load_rows
from .objective import TaskModel,batch,fo_step,zo_step
from .checkpointing import make_io_group,wait_for_io,save_checkpoint


def toy_rows(task):
    rows=[]
    for i in range(4):
        base=dict(id=i,ids=[1,3+i,7,8],labels=[-100,-100,8,2],answer_tokens=2)
        if task=='squad':rows.append(base)
        else:
            rows.append(dict(id=i,label=i%2,options=[dict(ids=[1,3+i,7],labels=[-100,-100,k],answer_tokens=1) for k in (8,9)]))
    return rows


def tiny(rank,world,device,io_group,checkpoint_root):
    from llama_pair.tests.test_pair import toy
    results=[]
    for family in ['dense','recurrent']:
        for task in ['sst2','squad']:
            original=toy(family);base=TaskModel(family,original.inner)
            ref=copy.deepcopy(base).to(device).train()
            model=wrap_fsdp(base,device);checkpoint_blocks(model);model.train()
            a=make_fo_optimizer(ref,'adam',1e-4);b=make_fo_optimizer(model,'adam',1e-4)
            rows=toy_rows(task)
            for step in range(2):
                all_batches=[batch(task,r,device,0,23817,step) for r in rows]
                a.zero_grad(set_to_none=True)
                count=sum(n for _,n in all_batches)
                expected=sum(ref(**x)/count for x,_ in all_batches)
                expected.backward();torch.nn.utils.clip_grad_norm_(ref.parameters(),1.);a.step()
                actual=fo_step(model,all_batches[rank::world],b,world,1.)
                torch.testing.assert_close(torch.tensor(actual['loss']),expected.detach().cpu(),rtol=2e-4,atol=2e-6)
                with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,FullStateDictConfig(offload_to_cpu=True,rank0_only=False)):
                    state={k:v.cpu() for k,v in model.state_dict().items()}
                torch.testing.assert_close(state,{k:v.cpu() for k,v in ref.state_dict().items()},rtol=2e-4,atol=3e-6)
                if step==0:
                    folder=checkpoint_root/f'{family}_{task}'
                    save_checkpoint(folder,model,b,dict(family=family,task=task),1,rank,world,io_group)
                    # Corrupt live state, then restore both weights and Adam history.
                    with torch.no_grad():
                        for parameter in model.parameters():parameter.add_(0.5)
                    b.state.clear()
                    stored=torch.load(folder/'step_000001/model.pt',map_location='cpu',weights_only=False)
                    wait_for_io(io_group)
                    with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,FullStateDictConfig(offload_to_cpu=True,rank0_only=False)):
                        model.load_state_dict(stored['model'])
                    b.load_state_dict(torch.load(folder/f'step_000001/optimizer_rank{rank:03d}.pt',map_location='cpu',weights_only=False))
                    wait_for_io(io_group)
            results.append(dict(family=family,task=task,status='passed',steps=2,checkpoint_roundtrip=True))
            del model,ref,a,b;torch.cuda.empty_cache()
    return results


def main():
    p=argparse.ArgumentParser();p.add_argument('--tiny',action='store_true')
    p.add_argument('--task',choices=['sst2','squad']);p.add_argument('--family',choices=['dense','recurrent'])
    p.add_argument('--mode',choices=['full','mezo']);p.add_argument('--model-dir');p.add_argument('--data-dir',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rank,world,local=(int(os.environ.get(k,d)) for k,d in [('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')])
    device=torch.device(f'cuda:{local}');torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if world>1:dist.init_process_group('nccl')
    io_group=make_io_group(world)
    if a.tiny:
        if world!=2:raise ValueError('Tiny distributed check requires two GPUs')
        result=tiny(rank,world,device,io_group,a.output.parent/'checkpoint_roundtrip')
    else:
        if (a.mode=='full' and world!=2) or (a.mode=='mezo' and world!=1):raise ValueError('Unexpected world size')
        rows=load_rows(a.data_dir/'train.jsonl');manifest=json.loads((a.data_dir/'manifest.json').read_text())
        def size(row,key):return max((len(o['ids']) if key=='input' else o['answer_tokens']) for o in row['options']) if a.task=='sst2' else (len(row['ids']) if key=='input' else row['answer_tokens'])
        stress=list({r['id']:r for r in [max(rows,key=lambda r:size(r,'input')),max(rows,key=lambda r:size(r,'target'))]}.values())
        model=TaskModel.load(a.family,a.model_dir)
        wait_for_io(io_group)
        model=wrap_fsdp(model,device) if world>1 else model.to(device)
        if a.mode=='full':checkpoint_blocks(model)
        opt=make_fo_optimizer(model,'adam',1e-5) if a.mode=='full' else None
        result=[]
        for i,row in enumerate(stress):
            for j in range(2):
                step=2*i+j;count=8 if a.mode=='full' else 16
                batches=[batch(a.task,row,device,manifest['pad_id'],23817,step) for _ in range(count//world)]
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.monotonic()
                if a.mode=='full':model.train();metrics=fo_step(model,batches,opt,world)
                else:model.eval();metrics=zo_step(model,batches,step,1e-6)
                torch.cuda.synchronize();peak=torch.tensor(torch.cuda.max_memory_allocated(),device=device)
                if world>1:dist.all_reduce(peak,op=dist.ReduceOp.MAX)
                result.append(dict(step=step+1,example_id=row['id'],input_tokens=size(row,'input'),
                                   answer_tokens=size(row,'target'),seconds=time.monotonic()-started,
                                   peak_allocated_gib=int(peak)/2**30,**metrics))
    if rank==0:write_json(a.output,dict(status='passed',results=result))
    if world>1:
        torch.cuda.synchronize();torch.cuda.empty_cache();wait_for_io(io_group)
        dist.destroy_process_group(io_group);dist.destroy_process_group()


if __name__=='__main__':main()
