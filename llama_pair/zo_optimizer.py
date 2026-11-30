"""Standard SGD/momentum/AdamW updates with seed-replayed ZO gradients.

Only one parameter's gradient is materialized at a time. Moment tensors are
ordinary FP32 optimizer states on the parameter device; no full .grad buffer.
"""
import math
import torch
from raven_mezo.estimators import directions


class StreamingZO(torch.optim.Optimizer):
    def __init__(self, params, lr, kind='sgd', momentum=0., betas=(.9,.999), eps=1e-8):
        if kind not in ('sgd','adamw') or not 0<=momentum<1 or lr<0 or eps<=0:
            raise ValueError('Invalid streaming optimizer settings')
        if kind=='adamw' and momentum!=0:
            raise ValueError('AdamW uses betas, not SGD momentum')
        super().__init__(params,dict(lr=lr,kind=kind,momentum=momentum,betas=betas,eps=eps,weight_decay=0.))

    @torch.no_grad()
    def step_seed(self, coefficient, seed, lr):
        if not math.isfinite(coefficient) or not math.isfinite(lr) or lr<0:
            raise FloatingPointError('Invalid ZO update')
        # One parameter group retains the same RNG stream/order as original MeZO.
        if len(self.param_groups)!=1:
            raise ValueError('Expected one parameter group')
        group=self.param_groups[0]; group['lr']=lr
        params=group['params']
        for p,g in zip(params,directions(params,seed),strict=True):
            if p.grad is not None:
                raise RuntimeError('Streaming ZO expects no .grad buffers')
            if group['kind']=='sgd' and group['momentum']==0:
                p.add_(g,alpha=-lr*coefficient)
                continue
            g.mul_(coefficient)
            state=self.state[p]
            if group['kind']=='sgd':
                if 'momentum_buffer' not in state:
                    state['momentum_buffer']=g.clone()
                else:
                    state['momentum_buffer'].mul_(group['momentum']).add_(g)
                p.add_(state['momentum_buffer'],alpha=-lr)
            else:
                if not state:
                    state.update(step=0,exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
                state['step']+=1
                b1,b2=group['betas']; step=state['step']
                m,v=state['exp_avg'],state['exp_avg_sq']
                m.lerp_(g,1-b1)
                v.mul_(b2).addcmul_(g,g,value=1-b2)
                denom=v.sqrt().div_(math.sqrt(1-b2**step)).add_(group['eps'])
                p.addcdiv_(m,denom,value=-lr/(1-b1**step))


def make_zo_optimizer(model, kind='sgd', momentum=0., lr=1e-5):
    # Preserve original SGD arithmetic and legacy optimizer-free checkpoints.
    if kind=='sgd' and momentum==0:
        return None
    return StreamingZO(model.parameters(),lr,kind,momentum)
