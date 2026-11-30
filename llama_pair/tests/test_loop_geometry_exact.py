import copy

import pytest
import torch
from torch import nn
from torch.nn.attention import sdpa_kernel, SDPBackend

from llama_pair.loop_geometry import LoopModel, dot, normalized
from llama_pair.loop_geometry_exact import ExactGeometry, exact_power, project_out, trace_statistics
from llama_pair.tests.test_loop_geometry import linear_problem
from llama_pair.tests.test_pair import toy, batch


def test_exact_ggn_and_power_match_explicit_matrix():
    torch.set_num_threads(1)
    model,b,matrix=linear_problem()
    engine=ExactGeometry(model,[b]); engine.prepare()
    v=engine.random_vector(31)
    product,info=engine.matvec(v)
    torch.testing.assert_close(product['head.weight'].flatten(),matrix@v['head.weight'].flatten(),rtol=1e-12,atol=1e-12)
    assert abs(info['derivative']-dot(engine.gradient,v))<1e-12
    assert abs(info['ggn_quadratic']-dot(v,product))<1e-12
    u,top=exact_power(engine,lambda row:None,iterations=100,tolerance=1e-4)
    assert top['converged']
    assert abs(top['lambda_max_estimate']/float(torch.linalg.eigvalsh(matrix)[-1])-1)<1e-6
    assert engine.assert_restored()==engine.base


@pytest.mark.parametrize('loops',[1,4,16])
@pytest.mark.parametrize('scope',['all','loop'])
def test_recurrent_forward_reverse_ad_identity_and_symmetry(loops,scope):
    torch.set_num_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        model=LoopModel(toy('recurrent').eval(),loops,recompute=True)
        engine=ExactGeometry(model,[batch()]); engine.prepare(); engine.set_scope(scope)
        v,w=engine.random_vector(7),engine.random_vector(11)
        gv,a=engine.matvec(v); gw,c=engine.matvec(w)
        grad={k:engine.gradient[k] for k in engine.scope}
        assert a['primal_max_abs_error']==0
        assert a['derivative']==pytest.approx(dot(grad,v),rel=2e-4,abs=2e-6)
        assert dot(v,gv)==pytest.approx(a['ggn_quadratic'],rel=2e-4,abs=2e-6)
        assert dot(v,gw)==pytest.approx(dot(w,gv),rel=2e-4,abs=2e-6)
        engine.assert_restored()


def test_deflated_trace_identity_with_complete_basis():
    model,b,matrix=linear_problem()
    engine=ExactGeometry(model,[b]); engine.prepare()
    u=normalized(engine.random_vector(3))
    known=engine.directional(u)[0]['ggn_quadratic']
    qs=[]
    for i in range(15):
        v={'head.weight':torch.zeros_like(u['head.weight'])}
        v['head.weight'].view(-1)[i]=15**.5
        v=project_out(v,u)
        qs.append(engine.directional(v)[0]['ggn_quadratic'])
    stats=trace_statistics(qs,known)
    assert stats['estimate']==pytest.approx(float(matrix.trace()),rel=1e-12)


def test_exact_microbatch_invariance_and_dual_exception_restoration():
    model,b,_=linear_problem()
    micro=[dict(x=b['x'][i:i+1],labels=b['labels'][i:i+1]) for i in range(4)]
    a,c=ExactGeometry(model,[b]),ExactGeometry(copy.deepcopy(model),micro)
    a.prepare(); c.prepare(); v=a.random_vector(5)
    ga,ia=a.matvec(v); gc,ic=c.matvec(v)
    torch.testing.assert_close(ga['head.weight'],gc['head.weight'],rtol=1e-12,atol=1e-12)
    assert ia['ggn_quadratic']==pytest.approx(ic['ggn_quadratic'],rel=1e-12)
    with pytest.raises(RuntimeError):
        with a.dual_parameters(v):
            raise RuntimeError('Injected failure')
    assert a.assert_restored()==a.base
    assert a.directional(v)[0]['derivative']==pytest.approx(dot(a.gradient,v),abs=1e-12)
