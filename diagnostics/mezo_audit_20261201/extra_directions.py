"""Check two further random directions at the same real-model diagnostic point."""
import argparse
import json
import math
from pathlib import Path
import torch
from audit_mezo import objective
from llama_pair.model import PairModel
from raven_mezo.data import load_rows,collate

p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--output',required=True);args=p.parse_args()
torch.set_num_threads(8);torch.set_num_interop_threads(1)
root=Path('/data_fs/zhangyuxuan/RavenMeZO');data=root/'studies/apigen_20261130/data'
rows=load_rows(data/'train.jsonl');manifest=json.loads((data/'manifest.json').read_text())
indices=sorted(range(len(rows)),key=lambda i:len(rows[i]['ids']))[:2]
batches=[collate([rows[i]],torch.device('cpu'),manifest['pad_id'],23817,0) for i in indices]
model=PairModel.load(args.family,root/f'llama32_pair_20261129/models/{args.family}').eval()
params=list(model.parameters());count=sum(int(b['labels'].ne(-100).sum()) for b in batches)
base=0.
for b in batches:
    loss=model(b['ids'],b['seeds'],b['lengths'],b['labels'])/count
    base+=float(loss.detach());loss.backward()
originals=[p.detach().clone() for p in params]
result=dict(family=args.family,device='cpu',row_indices=indices,loss=base,seeds=[])
out=Path(args.output)
with torch.no_grad():
    for seed in [1012348,2012351]:
        torch.manual_seed(seed);dot=0.
        for param in params:
            z=torch.normal(0.,1.,size=param.shape,dtype=param.dtype)
            if param.grad is not None:
                for g,v in zip(param.grad.flatten().split(1_000_000),z.flatten().split(1_000_000)):
                    dot+=float((g.double()*v.double()).sum())
        probes=[]
        for eps in [1e-3,1e-4]:
            values=[]
            for sign in [1,-1]:
                torch.manual_seed(seed)
                for param,orig in zip(params,originals):
                    z=torch.normal(0.,1.,size=param.shape,dtype=param.dtype)
                    param.copy_(orig+sign*eps*z)
                values.append(float(objective(model,batches)))
            fd=(values[0]-values[1])/(2*eps)
            probes.append(dict(epsilon=eps,derivative=fd,relative_error=abs(fd-dot)/max(abs(dot),1e-30),
                               plus=values[0],minus=values[1],probe_mean_bias=sum(values)/2-base))
        for param,orig in zip(params,originals):param.copy_(orig)
        result['seeds'].append(dict(seed=seed,exact_dot=dot,probes=probes))
        out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['seeds'][-1]),flush=True)
print('AUDIT_COMPLETE',flush=True)
