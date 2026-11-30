import copy
import pytest
import torch
from torch import nn
from raven_mezo.estimators import directions
from llama_pair.zo_optimizer import StreamingZO
from llama_pair.train import mezo_batch
from llama_pair.tests.test_pair import toy,batch


@pytest.mark.parametrize('kind,momentum',[('sgd',0.),('sgd',.9),('adamw',0.)])
def test_streaming_matches_torch_and_resumes(kind,momentum):
    torch.manual_seed(8)
    a=nn.Sequential(nn.Linear(7,4),nn.Linear(4,3)).double()
    b=copy.deepcopy(a)
    opt=StreamingZO(a.parameters(),lr=.001,kind=kind,momentum=momentum)
    ref=(torch.optim.SGD(b.parameters(),lr=.001,momentum=momentum) if kind=='sgd' else
         torch.optim.AdamW(b.parameters(),lr=.001,weight_decay=0,foreach=False))
    for step in range(5):
        seed=71+step; coefficient=[.3,-.7,0.,1.2,-.15][step]; lr=.001/(step+1)
        for p,z in zip(b.parameters(),directions(list(b.parameters()),seed),strict=True):
            p.grad=z*coefficient
        ref.param_groups[0]['lr']=lr; ref.step(); ref.zero_grad(set_to_none=True)
        opt.step_seed(coefficient,seed,lr)
        for p,q in zip(a.parameters(),b.parameters(),strict=True):
            torch.testing.assert_close(p,q,rtol=1e-12,atol=1e-12)
            assert p.grad is None
        if step==1:
            state=copy.deepcopy(opt.state_dict())
            a=copy.deepcopy(a)
            opt=StreamingZO(a.parameters(),lr=.7,kind=kind,momentum=momentum)
            opt.load_state_dict(state)


@pytest.mark.parametrize('family',['dense','recurrent'])
@pytest.mark.parametrize('kind,momentum',[('sgd',.9),('adamw',0.)])
def test_global_batch_probe_invariance_with_stateful_optimizers(family,kind,momentum):
    torch.set_num_threads(1)
    a=toy(family); b=copy.deepcopy(a); data=batch()
    micros=[dict(ids=data['ids'][i:i+1,:n],labels=data['labels'][i:i+1,:n],seeds=[data['seeds'][i]],lengths=[n]) for i,n in enumerate(data['lengths'])]
    oa=StreamingZO(a.parameters(),1e-5,kind,momentum)
    ob=StreamingZO(b.parameters(),1e-5,kind,momentum)
    for step in range(2):
        x=mezo_batch(a,[data],step,1e-5,optimizer=oa)
        y=mezo_batch(b,micros,step,1e-5,optimizer=ob)
        assert x['zo_direction_seed']==y['zo_direction_seed']
        assert x['zo_coefficient']==pytest.approx(y['zo_coefficient'],rel=.02,abs=1e-3)
        for p,q in zip(a.parameters(),b.parameters(),strict=True):
            torch.testing.assert_close(p,q,rtol=3e-4,atol=3e-6)


def test_nonfinite_update_does_not_mutate_parameters():
    a=nn.Linear(2,2); original=copy.deepcopy(a.state_dict())
    opt=StreamingZO(a.parameters(),1e-5,'adamw')
    with pytest.raises(FloatingPointError):opt.step_seed(float('nan'),3,1e-5)
    assert not opt.state
    for k,v in original.items():torch.testing.assert_close(a.state_dict()[k],v,rtol=0,atol=0)
