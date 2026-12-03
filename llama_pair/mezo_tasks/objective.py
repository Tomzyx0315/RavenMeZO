"""Candidate-normalized SST-2 and answer-token SQuAD objectives."""
import math
import random
import torch
from torch.nn import functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from llama_pair.model import PairModel
from raven_mezo.data import collate
from raven_mezo.estimators import directions, probes, seed_for, sum_across_ranks, mezo_sgd_update


class TaskModel(PairModel):
    @classmethod
    def load(cls,family,directory):
        pair=PairModel.load(family,directory)
        return cls(family,pair.inner)

    def forward(self,ids,seeds,lengths=None,labels=None,target=None,scores_only=False):
        if target is None and not scores_only:
            return super().forward(ids,seeds,lengths,labels)
        if self.family=='dense':
            hidden=self.inner.model(input_ids=ids,use_cache=False).last_hidden_state
            head=self.inner.lm_head
        else:
            e,freqs=self.inner.prelude(ids)
            hidden=self.inner.initial_state(e,seeds,lengths)
            for i in range(4):hidden=self.inner.loop(e,hidden,freqs,i)
            raw=self.inner.raven
            for i,block in enumerate(raw.transformer.coda):hidden=block(hidden,freqs,-i-1,None,None)
            hidden=raw.transformer.ln_f(hidden);head=raw.lm_head
        active=labels!=-100
        token_nll=F.cross_entropy(head(hidden[active]).float(),labels[active],reduction='none')
        which=active.nonzero(as_tuple=True)[0]
        totals=torch.zeros(ids.shape[0],device=ids.device,dtype=token_nll.dtype).index_add(0,which,token_nll)
        scores=(-totals/active.sum(1)).reshape(-1,2)
        return scores if scores_only else F.cross_entropy(scores,target,reduction='sum')


def batch(task,row,device,pad_id,state_seed,step=0):
    if task=='squad':
        result=collate([row],device,pad_id,state_seed,step)
        return result,int((result['labels']!=-100).sum())
    options=[dict(o,id=row['id']) for o in row['options']]
    result=collate(options,device,pad_id,state_seed,step)
    # Both options share the same s0 on their common prefix, even if lengths differ.
    result['lengths']=[result['ids'].shape[1]]*2
    result['target']=torch.tensor([row['label']],device=device)
    return result,1


def indices(size,batch_size,seed,step):
    per_epoch=math.ceil(size/batch_size)
    epoch,within=divmod(step,per_epoch)
    order=list(range(size));random.Random(seed+epoch).shuffle(order)
    return order[within*batch_size:(within+1)*batch_size]


def fo_step(model,batches,optimizer,world=1,clip=1.):
    optimizer.zero_grad(set_to_none=True)
    device=batches[0][0]['ids'].device
    count=torch.tensor(sum(n for _,n in batches),device=device,dtype=torch.int64)
    sum_across_ranks(count)
    total=torch.zeros((),device=device,dtype=torch.float64)
    for b,_ in batches:
        loss=model(**b)/count
        (loss*world).backward();total+=loss.detach().double()
    sum_across_ranks(total)
    norm=model.clip_grad_norm_(clip) if isinstance(model,FSDP) else torch.nn.utils.clip_grad_norm_(model.parameters(),clip)
    if not torch.isfinite(total) or not torch.isfinite(norm):raise FloatingPointError('Nonfinite FO step')
    optimizer.step()
    return dict(loss=float(total),loss_kind='unperturbed',grad_norm=float(norm),objective_units=int(count))


@torch.no_grad()
def zo_step(model,batches,step,lr,zo_seed=12345,epsilon=1e-3):
    params=list(model.parameters());count=sum(n for _,n in batches)
    if count<=0:raise ValueError('No supervised units')
    seed=seed_for(zo_seed,step)
    def objective():
        total=torch.zeros((),device=params[0].device,dtype=torch.float64)
        for b,_ in batches:total+=model(**b).double()/count
        return total
    with probes(params,seed,epsilon) as minus:
        positive=objective();minus();negative=objective()
    coefficient=float((positive-negative)/(2*epsilon))
    if not math.isfinite(coefficient) or not torch.isfinite(positive+negative):raise FloatingPointError('Nonfinite MeZO step')
    z2=sum(float(z.square().sum()) for z in directions(params,seed))
    info=dict(loss=float((positive+negative)/2),loss_kind='probe_mean',grad_norm=abs(coefficient)*math.sqrt(z2),
              objective_units=count,zo_coefficient=coefficient,zo_direction_seed=seed,
              zo_plus_loss=float(positive),zo_minus_loss=float(negative))
    mezo_sgd_update(model,info,lr)
    return info


@torch.no_grad()
def validate(model,task,rows,pad_id,device,rank=0,world=1):
    model.eval();totals=torch.zeros(2,device=device,dtype=torch.float64)
    for i in range(rank,math.ceil(len(rows)/world)*world,world):
        b,n=batch(task,rows[i if i<len(rows) else 0],device,pad_id,98412)
        loss=model(**b)
        if i<len(rows):totals[0]+=loss.double();totals[1]+=n
    sum_across_ranks(totals)
    return dict(loss=float(totals[0]/totals[1]),objective_units=int(totals[1]),examples=len(rows))
