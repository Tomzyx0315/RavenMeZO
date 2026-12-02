import copy
import json
from pathlib import Path

import pytest
import torch

from llama_pair.apigen import long_run as queue
from llama_pair.apigen.long_train import make_config,check_config,restore,run_training
from llama_pair.tests.test_pair import toy


def make_plan(family='dense'):
    return dict(shared=dict(epsilon=1e-4,total_steps=3,batch_size=2,seed=42,state_seed=23817,
                            zo_seed=12345,eval_every=2,checkpoints=[2,3]),
                data_sha256='test-data',code_hashes={'test':'fixed'},
                jobs=[dict(id=family,family=family,lr=3e-6)])


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_constant_lr_exact_resume_across_epoch(tmp_path,family):
    torch.set_num_threads(1)
    rows=[dict(id=i,ids=[1,i+3,i+4],labels=[-100,i+4,2]) for i in range(3)]
    plan=make_plan(family);config=make_config(plan,plan['jobs'][0]);check_config(config)
    continuous=toy(family);interrupted=copy.deepcopy(continuous)
    device=torch.device('cpu')
    run_training(continuous,rows,rows,0,tmp_path/'continuous',config,0,device)
    done=run_training(interrupted,rows,rows,0,tmp_path/'resume',config,0,device,lambda:True)
    assert done==1
    resumed=toy(family);step=restore(resumed,tmp_path/'resume/step_000001',config)
    run_training(resumed,rows,rows,0,tmp_path/'resume',config,step,device)
    for a,b in zip(continuous.parameters(),resumed.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    metrics=[json.loads(x) for x in (tmp_path/'resume/metrics.jsonl').read_text().splitlines()]
    train=[x for x in metrics if x['event']=='train']
    assert [x['step'] for x in train]==[1,2,3]
    assert all(x['lr']==3e-6 for x in train)
    assert [x['zo_direction_seed'] for x in train]==[12345,1012348,2012351]
    assert (tmp_path/'resume/step_000003/complete.json').exists()
    assert not resumed.training
    bad=dict(config,epsilon=1e-3)
    with pytest.raises(ValueError,match='mismatch'):
        restore(toy(family),tmp_path/'resume/step_000003',bad)


def test_setup_pins_original_start_and_budget(tmp_path,monkeypatch):
    old=tmp_path/'old';old.mkdir();root=tmp_path/'new'
    shared=dict(train_examples=58204,max_new_tokens=512,eval_state_seed=98412,eval_examples=512,
                batch_size=16,seed=42,state_seed=23817,zo_seed=12345)
    (old/'plan.json').write_text(json.dumps(dict(shared=shared,base_storage='/models',data_storage='/data',
                                                code_hashes={'old':'fixed'},data_sha256='data')))
    monkeypatch.setattr(queue,'UPSTREAM',old)
    monkeypatch.setattr(queue,'BASE_HASHES',lambda:{'old':'fixed'})
    monkeypatch.setattr(queue,'code_hashes',lambda:{'old':'fixed','new':'fixed'})
    plan=queue.setup(root)
    assert len(plan['jobs'])==2
    assert plan['starts_from']=='released originals; no warm start'
    assert plan['shared']['total_steps']==20000 and plan['shared']['epsilon']==1e-4
    assert plan['shared']['checkpoints']==[3638,8000,12000,16000,20000]
    for job in plan['jobs']:
        config=make_config(plan,job);check_config(config)
        assert config['lr']==3e-6 and config['lr_schedule']=='constant' and config['warmup_fraction']==0
        command=queue.training_command(job,plan,root/'train')
        assert 'llama_pair.apigen.long_train' in command and '--resume' not in command
    with pytest.raises(ValueError,match='already exists'):queue.setup(root)


def test_predecessor_dispatch_and_reservations(tmp_path,monkeypatch):
    (tmp_path/'setup').mkdir()
    (tmp_path/'plan.json').write_text(json.dumps({'jobs':[{'id':'one'},{'id':'two'}]}))
    record=[dict(id='one',session='worker-one',gpus=[2,3])]
    (tmp_path/'setup/launches.json').write_text(json.dumps(record))
    monkeypatch.setattr(queue,'session_exists',lambda name:True)
    assert queue.upstream_state(tmp_path)==(['two'],{2,3})
    record.append(dict(id='two',session='worker-two',gpus=[4,5]))
    (tmp_path/'setup/launches.json').write_text(json.dumps(record))
    assert queue.upstream_state(tmp_path)==([],{2,3,4,5})
    (tmp_path/'runs/one').mkdir(parents=True)
    (tmp_path/'runs/one/exit_code').write_text('0\n')
    assert queue.upstream_state(tmp_path)==([],{4,5})
    (tmp_path/'runs/one/exit_code').write_text('1\n')
    with pytest.raises(RuntimeError,match='failed'):queue.upstream_state(tmp_path)


def test_missing_predecessor_controller_is_not_idle(tmp_path,monkeypatch):
    (tmp_path/'setup').mkdir()
    (tmp_path/'plan.json').write_text('{"jobs":[{"id":"one"}]}')
    monkeypatch.setattr(queue,'session_exists',lambda name:False)
    with pytest.raises(RuntimeError,match='queue is not running'):queue.upstream_state(tmp_path)
