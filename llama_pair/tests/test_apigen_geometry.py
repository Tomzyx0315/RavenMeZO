import copy
import json
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend

from llama_pair.apigen.geometry import measured_model,objective_on,stream_vector,disposable_step,curvature_and_steps,spectrum
from llama_pair.apigen import geometry_queue as queue
from llama_pair.loop_geometry import dot
from llama_pair.loop_geometry_exact import ExactGeometry
from llama_pair.tests.test_pair import toy,batch
from llama_pair.tests.test_loop_geometry import linear_problem


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_geometry_matches_training_forward_gradients_and_ad(family):
    torch.set_num_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        pair=toy(family).eval();reference=copy.deepcopy(pair);model=measured_model(pair);b=batch()
        expected=reference(b['ids'],b['seeds'],b['lengths'],b['labels'])
        actual=F.cross_entropy(model(b),b['labels'][b['labels']!=-100],reduction='sum')
        torch.testing.assert_close(actual,expected)
        actual.backward();expected.backward()
        for p,q in zip(pair.parameters(),reference.parameters()):
            torch.testing.assert_close(p.grad,q.grad,rtol=2e-4,atol=3e-6)
        engine=ExactGeometry(model,[b]);engine.prepare();engine.set_scope('all')
        z=stream_vector(engine,12345);product,info=engine.matvec(z)
        assert info['derivative']==pytest.approx(dot(engine.gradient,z),rel=1e-3,abs=1e-6)
        assert info['ggn_quadratic']==pytest.approx(dot(z,product),rel=1e-3,abs=1e-6)
        assert info['primal_max_abs_error']<=1e-4
        engine.assert_restored()


def test_disposable_update_matches_direct_update_and_restores_on_error():
    model,b,_=linear_problem();engine=ExactGeometry(model,[b]);engine.prepare()
    heldout=[dict(x=-b['x'],labels=b['labels'].roll(1))]
    base=objective_on(model,heldout);z=stream_vector(engine,31);info,_=engine.directional(z)
    coefficient=dot(engine.gradient,z);lr=.01
    reference=copy.deepcopy(model)
    with torch.no_grad():
        for name,p in reference.named_parameters():p.add_(z[name],alpha=-lr*coefficient)
    result=disposable_step(engine,heldout,z,coefficient,lr,coefficient,info['ggn_quadratic'],base)
    assert result['train_loss']==pytest.approx(objective_on(reference,[b]),abs=1e-12)
    assert result['dev_loss']==pytest.approx(objective_on(reference,heldout),abs=1e-12)
    assert engine.assert_restored()==engine.base
    with pytest.raises(KeyError):
        disposable_step(engine,[{}],z,coefficient,lr,coefficient,info['ggn_quadratic'],base)
    assert engine.assert_restored()==engine.base


def test_step_statistics_and_curvature_match_explicit_linear_problem():
    model,b,matrix=linear_problem();engine=ExactGeometry(model,[b]);engine.prepare()
    settings=dict(fo_step_lrs=[1e-4,1e-3],zo_step_lrs=[1e-4,1e-3],step_epsilons=[1e-3,1e-4],
                  step_directions=2,gradient_radii=[1e-3,3e-3])
    records=[];result=curvature_and_steps(engine,[b],settings,records.append)
    g=engine.gradient['head.weight'].flatten()
    assert result['gradient_ggn_rayleigh']==pytest.approx(float(g@matrix@g/(g@g)),rel=1e-12)
    assert len([r for r in records if r['event']=='single_step'])==14
    assert len(result['single_steps'])==8
    for row in result['single_steps']:
        assert row['directions']==(1 if row['method']=='fo_sgd' else 2)
        assert row['train_decrease']['mean']==row['dev_decrease']['mean']
    for row in result['fd_error']:assert row['relative_rmse']<1e-4
    for row in result['gradient_loss_curvature']:
        assert row['finite_difference_hessian_rayleigh']==pytest.approx(result['gradient_ggn_rayleigh'],rel=1e-5)
    engine.assert_restored()


def test_spectrum_reports_validated_ad_and_conditional_trace(tmp_path):
    model,b,matrix=linear_problem();engine=ExactGeometry(model,[b]);engine.prepare()
    settings=dict(power_iterations=100,min_trace_probes=64,max_trace_probes=256)
    result=spectrum(engine,settings,lambda row:None,tmp_path)
    assert result['lambda_max_estimate']==pytest.approx(float(torch.linalg.eigvalsh(matrix)[-1]),rel=1e-3)
    assert abs(result['trace']['estimate']-float(matrix.trace()))<5*result['trace']['standard_error']
    assert result['forward_reverse_relative_rmse']<1e-12
    assert len(result['top_example_contributions'])==1
    assert (tmp_path/'top_direction.pt').exists()
    assert engine.assert_restored()==engine.base


def test_checkpoint_requires_complete_marker_and_expected_step(tmp_path):
    assert queue.checkpoint_ready(dict(checkpoint=None,completed_steps=0))
    job=dict(checkpoint=str(tmp_path),completed_steps=3638)
    assert not queue.checkpoint_ready(job)
    (tmp_path/'complete.json').write_text('{"completed_steps":3638}')
    with pytest.raises(ValueError,match='without model'):queue.checkpoint_ready(job)
    (tmp_path/'model.pt').write_bytes(b'test')
    assert queue.checkpoint_ready(job)
    (tmp_path/'complete.json').write_text('{"completed_steps":1819}')
    with pytest.raises(ValueError,match='wrong step'):queue.checkpoint_ready(job)


def test_two_predecessor_queues_reserve_running_gpus(tmp_path,monkeypatch):
    entries=[]
    for i in [0,1]:
        root=tmp_path/str(i);(root/'setup').mkdir(parents=True)
        (root/'plan.json').write_text(json.dumps({'jobs':[{'id':f'job{i}'}]}))
        entries.append(dict(study=str(root),session=f'queue{i}'))
    monkeypatch.setattr(queue,'session_exists',lambda name:True)
    assert queue.predecessors_state(entries)==(['job0','job1'],set())
    for i in [0,1]:
        root=Path(entries[i]['study'])
        (root/'setup/launches.json').write_text(json.dumps([dict(id=f'job{i}',session=f'worker{i}',gpus=[i])]))
    assert queue.predecessors_state(entries)==([],{0,1})
    root=Path(entries[0]['study']);(root/'runs/job0').mkdir(parents=True)
    (root/'runs/job0/exit_code').write_text('1')
    with pytest.raises(RuntimeError,match='Training failed'):queue.predecessors_state(entries)


def test_fixed_samples_and_paired_eight_checkpoint_plan(tmp_path,monkeypatch):
    data=tmp_path/'data';data.mkdir()
    (data/'manifest.json').write_text('{}')
    for split,offset in [('train',0),('dev',100),('test',200)]:
        (data/f'{split}.jsonl').write_text(''.join(json.dumps(dict(id=offset+i,ids=[1,2],labels=[-100,2]))+'\n' for i in range(40)))
    old=tmp_path/'sweep';long=tmp_path/'long';old.mkdir();long.mkdir()
    (old/'plan.json').write_text(json.dumps(dict(code_hashes={'old':'ok'},data_storage=str(data),
                                                data_sha256=queue.fingerprint(data),base_storage='/models')))
    (long/'plan.json').write_text(json.dumps(dict(code_hashes={'long':'ok'},jobs=[dict(id=f'{f}_long',family=f) for f in ['dense','recurrent']])))
    monkeypatch.setattr(queue.sweep,'STUDY',old);monkeypatch.setattr(queue.long_run,'STUDY',long)
    monkeypatch.setattr(queue.sweep,'code_hashes',lambda:{'old':'ok'})
    monkeypatch.setattr(queue.long_run,'code_hashes',lambda:{'long':'ok'})
    monkeypatch.setattr(queue,'code_hashes',lambda:{'geometry':'ok'})
    plan=queue.setup(tmp_path/'geometry')
    assert len(plan['jobs'])==8 and len(plan['sample']['train']['ids'])==32
    assert plan['sample']==queue.sample_rows(data)
    for family in ['dense','recurrent']:
        selected=[j for j in plan['jobs'] if j['family']==family]
        assert [j['completed_steps'] for j in selected]==[0,3638,3638,20000]
        for j in selected[1:3]:assert 'lr3e-06' in j['checkpoint']
    assert plan['settings']['step_directions']==16
    with pytest.raises(ValueError,match='already exists'):queue.setup(tmp_path/'geometry')
