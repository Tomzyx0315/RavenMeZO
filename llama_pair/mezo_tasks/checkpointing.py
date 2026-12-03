"""Keep disk I/O waits out of the NCCL process group's watchdog."""
from datetime import timedelta
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,FullStateDictConfig,StateDictType

from llama_pair.sweep import write_json


def make_io_group(world):
    return dist.new_group(backend='gloo',timeout=timedelta(hours=1)) if world>1 else None


def wait_for_io(group):
    if group is not None:
        if dist.get_backend(group)!='gloo':raise ValueError('Disk waits require a CPU process group')
        dist.barrier(group=group)


def check_resume_config(saved,current,allowed_previous_hashes=()):
    previous=saved.get('code_hashes')
    if previous!=current.get('code_hashes') and previous not in allowed_previous_hashes:
        raise ValueError('Unapproved previous code version')
    if {k:v for k,v in saved.items() if k!='code_hashes'}!={k:v for k,v in current.items() if k!='code_hashes'}:
        raise ValueError('Resume changes the experiment configuration')


def save_checkpoint(root,model,optimizer,config,step,rank,world,io_group=None):
    if world>1 and io_group is None:raise ValueError('Distributed saves require an I/O process group')
    target=Path(root)/f'step_{step:06d}'
    if rank==0:
        target.mkdir(parents=True,exist_ok=True)
        if (target/'complete.json').exists():raise ValueError('Refusing to overwrite a complete checkpoint')
    wait_for_io(io_group)
    if isinstance(model,FSDP):
        with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,
                                 FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
            state=model.state_dict()
    else:state=model.state_dict()
    # Finish GPU collectives before ranks spend unequal amounts of time writing.
    if next(model.parameters()).is_cuda:torch.cuda.synchronize()
    wait_for_io(io_group)
    started=time.monotonic()
    if rank==0:
        temporary=target/'model.tmp'
        torch.save(dict(model=state,config=config,completed_steps=step),temporary)
        temporary.replace(target/'model.pt')
    del state
    if optimizer is not None:
        temporary=target/f'optimizer_rank{rank:03d}.tmp'
        torch.save(optimizer.state_dict(),temporary)
        temporary.replace(target/f'optimizer_rank{rank:03d}.pt')
    write_json(target/f'io_rank{rank:03d}.json',dict(write_seconds=time.monotonic()-started,backend='gloo' if world>1 else 'single'))
    wait_for_io(io_group)
    if rank==0:
        write_json(target/'complete.json',dict(completed_steps=step,world_size=world,optimizer=optimizer is not None))
        temporary=Path(root)/'latest.tmp';temporary.write_text(target.name+'\n');temporary.replace(Path(root)/'latest.txt')
    wait_for_io(io_group)
