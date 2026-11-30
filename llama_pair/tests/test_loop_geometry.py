import copy

import pytest
import torch
from torch import nn

from llama_pair.loop_geometry import Geometry, LoopModel, dot, normalized, power_iteration
from llama_pair.tests.test_pair import toy, batch


@pytest.mark.parametrize('loops', [1,2,4,8,16])
def test_diagnostic_matches_published_forward_and_all_gradients(loops):
    torch.set_num_threads(1)
    pair = toy('recurrent').eval()
    ref = copy.deepcopy(pair)
    model = LoopModel(pair, loops, recompute=True)
    b = batch()
    logits = model(b)
    e, _ = ref.inner.prelude(b['ids'])
    state = ref.inner.initial_state(e, b['seeds'], b['lengths'])
    out = ref.inner.raven(b['ids'], input_states=state, num_steps=(0,loops), use_cache=False,
                         output_details={'return_logits':True,'return_latents':False,
                                         'return_head':False,'return_stats':False})
    expected = out.logits[b['labels'] != -100]
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=2e-6)
    logits.square().mean().backward()
    expected.square().mean().backward()
    for p,q in zip(pair.parameters(),ref.parameters(),strict=True):
        assert p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad,q.grad,rtol=2e-4,atol=3e-6)


class LinearLogits(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3,5,bias=False).double()

    def forward(self,b):
        return self.head(b['x'])


def linear_problem():
    torch.manual_seed(11)
    model = LinearLogits()
    b = dict(x=torch.randn(4,3,dtype=torch.float64),labels=torch.tensor([0,1,2,3]))
    probs = model(b).detach().softmax(-1)
    matrix = sum(torch.kron(torch.diag(p)-p[:,None]*p[None,:],x[:,None]*x[None,:])
                 for x,p in zip(b['x'],probs))/4
    return model,b,matrix


def test_ggn_product_and_top_eigenvalue_against_explicit_matrix():
    torch.set_num_threads(1)
    model,b,matrix = linear_problem()
    engine = Geometry(model,[b]); engine.prepare(); engine.set_scope('all')
    v = engine.random_vector(7)
    product,info = engine.matvec(v,1e-3)
    torch.testing.assert_close(product['head.weight'].flatten(),matrix@v['head.weight'].flatten(),rtol=1e-9,atol=1e-10)
    assert abs(dot(v,product)-info['ggn_quadratic'])<1e-9
    assert abs(info['hessian_quadratic']-info['ggn_quadratic'])<1e-5
    records=[]
    top=power_iteration(engine,records.append,50,1e-3,9,tolerance=.001,initial_radius=.01)
    assert top['converged']
    assert abs(top['lambda_max_estimate']/float(torch.linalg.eigvalsh(matrix)[-1])-1)<1e-5
    assert engine.assert_restored()==engine.base


def test_microbatch_partition_and_probe_exception_restore():
    torch.set_num_threads(1)
    model,b,_ = linear_problem()
    micro = [dict(x=b['x'][i:i+1],labels=b['labels'][i:i+1]) for i in range(4)]
    a,c = Geometry(model,[b]),Geometry(copy.deepcopy(model),micro)
    a.prepare(); c.prepare()
    v=a.random_vector(31)
    pa,_=a.matvec(v,1e-3); pc,_=c.matvec(v,1e-3)
    torch.testing.assert_close(pa['head.weight'],pc['head.weight'],rtol=1e-10,atol=1e-10)
    with pytest.raises(RuntimeError):
        with a.perturbed(v,.1):
            raise RuntimeError('deliberate probe failure')
    assert a.assert_restored()==a.base
