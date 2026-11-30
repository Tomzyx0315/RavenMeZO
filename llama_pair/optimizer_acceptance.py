"""Worst-length two-step GPU acceptance, including persistent optimizer states."""
import argparse
import json
from pathlib import Path
import time
import torch
from raven_mezo.data import collate,load_rows
from .model import PairModel
from .train import mezo_batch
from .zo_optimizer import make_zo_optimizer


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--family',required=True,choices=['dense','recurrent'])
    p.add_argument('--optimizer',required=True,choices=['momentum','adamw'])
    p.add_argument('--base-storage',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    base=Path(args.base_storage); data=base/'data/gsm8k'
    manifest=json.loads((data/'manifest.json').read_text())
    row=max(load_rows(data/'train.jsonl'),key=lambda r:len(r['ids']))
    model=PairModel.load(args.family,base/'models'/args.family).cuda().train()
    kind='sgd' if args.optimizer=='momentum' else 'adamw'
    momentum=.9 if args.optimizer=='momentum' else 0.
    opt=make_zo_optimizer(model,kind,momentum,1e-6)
    results=[]
    for step in range(2):
        batches=[collate([row],'cuda:0',manifest['pad_id'],23817,step) for _ in range(16)]
        torch.cuda.reset_peak_memory_stats(); started=time.monotonic()
        result=mezo_batch(model,batches,step,1e-6,optimizer=opt)
        torch.cuda.synchronize()
        state_bytes=sum(v.numel()*v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v,torch.Tensor))
        result.update(step=step+1,seconds=time.monotonic()-started,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,state_gib=state_bytes/2**30,longest_tokens=len(row['ids']))
        assert all(p.grad is None and torch.isfinite(p).all() for p in model.parameters())
        assert all(torch.isfinite(v).all() for st in opt.state.values() for v in st.values() if isinstance(v,torch.Tensor))
        results.append(result);print(json.dumps(result),flush=True)
    out=dict(status='passed',family=args.family,optimizer=args.optimizer,results=results)
    (root/'passed.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Acceptance passed',flush=True)


if __name__=='__main__':main()
