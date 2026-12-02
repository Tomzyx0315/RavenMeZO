"""Independent upstream MeZO audit; no training artifacts or GPUs are modified.

Execute the actual four upstream methods, extracted by AST to avoid their old
Trainer dependencies. Only bridge compute_loss and select a controlled seed.
"""
import argparse
import ast
import contextlib
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from llama_pair.model import PairModel
from llama_pair.train import mezo_batch
from raven_mezo.data import collate, indices_for_step, load_rows
from raven_mezo.estimators import directions, seed_for


def official_class(path):
    tree = ast.parse(path.read_text())
    source = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OurTrainer')
    names = {'zo_step', 'zo_forward', 'zo_update', 'zo_perturb_parameters'}
    methods = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(methods) == 4
    cls = ast.ClassDef(name='UpstreamMeZO', bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    ns = {'torch': torch, 'np': np}
    exec(compile(module, str(path), 'exec'), ns)
    return ns['UpstreamMeZO']


def objective(model, batches):
    # Independent token-mean reduction. Upstream non-classification training also
    # averages all unmasked answer tokens, not example means or microbatch means.
    losses = [model(b['ids'], b['seeds'], b['lengths'], b['labels']).double() for b in batches]
    count = sum(int(b['labels'].ne(-100).sum()) for b in batches)
    return torch.stack(losses).sum() / count


def reference(model, batches, step, lr, eps, Upstream):
    runner = Upstream()
    runner.args = SimpleNamespace(zo_eps=eps, weight_decay=0., gradient_accumulation_steps=1,
                                  non_diff=False, n_gpu=1)
    runner._prepare_inputs = lambda x: x
    runner.compute_loss_context_manager = contextlib.nullcontext
    captured = []
    def loss_bridge(m, x):
        val = objective(m, x)
        captured.append(float(val))
        return val
    runner.compute_loss = loss_bridge
    runner._get_learning_rate = lambda: lr
    runner.lr_scheduler = SimpleNamespace(step=lambda: None)
    seed = seed_for(12345, step)
    with patch.object(np.random, 'randint', return_value=seed):
        runner.zo_step(model, batches)
    runner.zo_update(model)
    return dict(plus=captured[0], minus=captured[1], coefficient=runner.projected_grad, seed=seed)


@torch.no_grad()
def compare_step(model, batches, step, lr, eps, Upstream):
    initial = {k: p.detach().clone() for k, p in model.named_parameters()}
    model.train()
    ours = mezo_batch(model, batches, step, lr, 12345, eps)
    result = {k: p.detach().clone() for k, p in model.named_parameters()}
    for k, p in model.named_parameters():
        p.copy_(initial[k])
    upstream = reference(model, batches, step, lr, eps, Upstream)
    diff2 = update2 = 0.
    max_abs = 0.
    # Work in chunks for the very large vocabulary matrices.
    for k, p in model.named_parameters():
        for q, a, b in zip(p.flatten().split(1_000_000), result[k].flatten().split(1_000_000), initial[k].flatten().split(1_000_000)):
            diff = (q - a).double()
            update = (q - b).double()
            max_abs = max(max_abs, float(diff.abs().max()))
            diff2 += float(diff.square().sum())
            update2 += float(update.square().sum())
    # Return the model to the shared unperturbed checkpoint for subsequent tests.
    for k, p in model.named_parameters():
        p.copy_(initial[k])
    return dict(step=step, lr=lr, epsilon=eps, ours=ours, official=upstream,
                coefficient_abs_difference=abs(ours['zo_coefficient']-upstream['coefficient']),
                coefficient_relative_difference=abs(ours['zo_coefficient']-upstream['coefficient'])/max(abs(upstream['coefficient']), 1e-30),
                update_difference_l2=math.sqrt(diff2), upstream_update_l2=math.sqrt(update2),
                relative_update_difference=math.sqrt(diff2/max(update2, 1e-300)),
                max_parameter_difference=max_abs)


@torch.no_grad()
def direction_and_restore(model, eps=1e-3):
    # Independent torch.normal/global RNG versus local-generator torch.randn.
    params=list(model.parameters())
    torch.manual_seed(12345)
    maximum=0.; error2=base2=0.
    for p, actual in zip(params, directions(params,12345)):
        z=torch.normal(0.,1.,size=p.shape,device=p.device,dtype=p.dtype)
        maximum=max(maximum,float((actual-z).abs().max()))
        base=p.detach().clone()
        p.add_(actual,alpha=eps);p.add_(actual,alpha=-2*eps);p.add_(actual,alpha=eps)
        for a,b in zip(p.flatten().split(1_000_000),base.flatten().split(1_000_000)):
            error2+=float((a-b).double().square().sum());base2+=float(b.double().square().sum())
        p.copy_(base)
    return dict(direction_max_difference=maximum, restore_error_l2=math.sqrt(error2),
                restore_relative_error=math.sqrt(error2/base2))


def derivative_check(model,batches,epsilons=(1e-2,1e-3,1e-4),seed=12345):
    model.eval();model.zero_grad(set_to_none=True)
    base=float(objective(model,batches).detach())
    count=sum(int(b['labels'].ne(-100).sum()) for b in batches)
    for b in batches:
        (model(b['ids'],b['seeds'],b['lengths'],b['labels'])/count).backward()
    torch.manual_seed(seed)
    dot=0.; norm2=0.
    for p in model.parameters():
        z=torch.normal(0.,1.,size=p.shape,dtype=p.dtype,device=p.device)
        if p.grad is not None:
            for g,v in zip(p.grad.flatten().split(1_000_000),z.flatten().split(1_000_000)):
                dot+=float((g.double()*v.double()).sum());norm2+=float(g.double().square().sum())
    model.zero_grad(set_to_none=True)
    originals=[p.detach().clone() for p in model.parameters()]
    probes=[]
    with torch.no_grad():
        for eps in epsilons:
            values=[]
            for sign in (1,-1):
                torch.manual_seed(seed)
                for p,orig in zip(model.parameters(),originals):
                    z=torch.normal(0.,1.,size=p.shape,dtype=p.dtype,device=p.device)
                    p.copy_(orig+sign*eps*z)
                values.append(float(objective(model,batches)))
            finite=(values[0]-values[1])/(2*eps)
            probes.append(dict(epsilon=eps,plus=values[0],minus=values[1],derivative=finite,
                               relative_error=abs(finite-dot)/max(abs(dot),1e-30),
                               probe_mean_bias=(values[0]+values[1])/2-base))
        for p,orig in zip(model.parameters(),originals):p.copy_(orig)
    return dict(examples=len(batches),target_tokens=count,loss=base,exact_dot=dot,fo_gradient_norm=math.sqrt(norm2),probes=probes)


@torch.no_grad()
def forward_checks(model,batches):
    # Full vocabulary projection versus optimized answer-only projection.
    b=batches[0]
    model.train();train=float(objective(model,[b]));again=float(objective(model,[b]))
    model.eval();evaluation=float(objective(model,[b]))
    logits=model(b['ids'],b['seeds'],b['lengths'])
    full=float(F.cross_entropy(logits.flatten(0,1),b['labels'].flatten(),ignore_index=-100))
    return dict(train=train,repeat=again,eval=evaluation,full_projection_ce=full,
                repeat_abs_difference=abs(train-again),train_eval_abs_difference=abs(train-evaluation),
                projection_abs_difference=abs(evaluation-full),
                dropout_modules=[dict(name=n,p=m.p) for n,m in model.named_modules() if isinstance(m,torch.nn.Dropout)],
                frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad))


def main():
    p=argparse.ArgumentParser();p.add_argument('--real',action='store_true');p.add_argument('--family',choices=['dense','recurrent']);p.add_argument('--output',required=True)
    args=p.parse_args();torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    src=Path(__file__).with_name('official_trainer.py');Upstream=official_class(src)
    report=dict(reference_url='https://github.com/princeton-nlp/MeZO/blob/main/large_models/trainer.py',
                reference_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),torch=torch.__version__,device='cpu',results=[])
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    def record(item):
        report['results'].append(item);target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(item),flush=True)
    if args.real:
        root=Path('/data_fs/zhangyuxuan/RavenMeZO');data=root/'studies/apigen_20261130/data'
        rows=load_rows(data/'train.jsonl');manifest=json.loads((data/'manifest.json').read_text())
        # Actual training's first GLOBAL batch, including its sample order and state seeds.
        ids=indices_for_step(len(rows),16,42,0)
        batches=[collate([rows[i]],torch.device('cpu'),manifest['pad_id'],23817,0) for i in ids]
        # A separate deterministic short pair makes the reverse-mode diagnostic economical.
        short=sorted(range(len(rows)),key=lambda i:len(rows[i]['ids']))[:2]
        small=[collate([rows[i]],torch.device('cpu'),manifest['pad_id'],23817,0) for i in short]
        families=[args.family] if args.family else ['dense','recurrent']
        for family in families:
            print(json.dumps(dict(event='loading',family=family,time=time.time())),flush=True)
            model=PairModel.load(family,root/f'llama32_pair_20261129/models/{family}')
            record(dict(family=family,event='forward',**forward_checks(model,small)))
            record(dict(family=family,event='directions_restore',**direction_and_restore(model)))
            record(dict(family=family,event='actual_global_batch_update',row_indices=ids,example_ids=[rows[i]['id'] for i in ids],
                        lengths=[len(rows[i]['ids']) for i in ids],
                        **compare_step(model,batches,0,1e-6,1e-3,Upstream)))
            record(dict(family=family,event='directional_derivative',row_indices=short,
                        **derivative_check(model,small)))
            del model
    else:
        from llama_pair.tests.test_pair import toy,batch
        b=batch();batches=[dict(ids=b['ids'][i:i+1,:n],labels=b['labels'][i:i+1,:n],seeds=[b['seeds'][i]],lengths=[n]) for i,n in enumerate(b['lengths'])]
        for family in ['dense','recurrent']:
            model=toy(family)
            record(dict(family=family,event='forward',**forward_checks(model,batches)))
            record(dict(family=family,event='directions_restore',**direction_and_restore(model)))
            for step in [0,1]:record(dict(family=family,event='update',**compare_step(model,batches,step,1e-4,1e-3,Upstream)))
            record(dict(family=family,event='directional_derivative',**derivative_check(model,batches)))
    print('AUDIT_COMPLETE',flush=True)


if __name__=='__main__':main()
