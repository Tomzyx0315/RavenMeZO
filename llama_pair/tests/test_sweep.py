from collections import Counter
from pathlib import Path
import json
import pytest

from llama_pair.sweep import grid,ready_gpus,training_command,validate_reused,pending_dependencies


def test_grid_has_paired_conditions_without_duplicate_baselines():
    jobs=grid()
    assert len(jobs)==20 and len({x['id'] for x in jobs})==20
    counts=Counter((x['mode'],x['optimizer'],x['momentum'],x['lr']) for x in jobs)
    assert set(counts.values())=={2}
    for condition in counts:
        matched=[x for x in jobs if (x['mode'],x['optimizer'],x['momentum'],x['lr'])==condition]
        assert {x['family'] for x in matched}=={'dense','recurrent'}
    assert not any(x['lr']==1e-5 and (x['mode']=='full' or (x['optimizer']=='sgd' and x['momentum']==0)) for x in jobs)


def test_idle_requires_consecutive_observations_and_respects_reservations():
    counts={}
    idle=[dict(index=0,idle=True),dict(index=1,idle=False),dict(index=2,idle=True)]
    assert ready_gpus(idle,counts,{2})==[]
    assert ready_gpus(idle,counts,{2})==[0]
    assert ready_gpus([dict(index=0,idle=False),dict(index=1,idle=True),dict(index=2,idle=True)],counts,{2})==[]
    assert ready_gpus(idle,counts,set())==[]
    assert ready_gpus(idle,counts,set())==[0,2]


def test_command_preserves_schedule_and_distinguishes_optimizers():
    shared=dict(epochs=3,batch_size=16,epsilon=1e-3,warmup_fraction=.03,seed=42,state_seed=23817,zo_seed=12345,eval_every=436,save_every=436)
    plan=dict(base_storage='/shared/base',shared=shared)
    for job in grid():
        c=training_command(job,plan,Path('/shared/run'))
        assert ('torch.distributed.run' in c)==(job['mode']=='full')
        assert c[c.index('--optimizer')+1]==job['optimizer']
        assert float(c[c.index('--momentum')+1])==job['momentum']
        assert float(c[c.index('--lr')+1])==job['lr']
        assert c[c.index('--epochs')+1]=='3'
        assert c[c.index('--epsilon')+1]=='0.001'


def test_reuse_rejects_mismatched_hyperparameters(tmp_path):
    shared=dict(epochs=3,batch_size=16,epsilon=.001,warmup_fraction=.03,seed=42,state_seed=23817,zo_seed=12345,total_steps=1306,checkpoints=[])
    job=dict(id='baseline',path=str(tmp_path),family='dense',mode='mezo',optimizer='sgd',momentum=0.,lr=1e-5)
    plan=dict(shared=shared,reused=[job],data_sha256='fixed')
    config={k:v for k,v in shared.items() if k!='checkpoints'}
    config.update({k:job[k] for k in ['family','mode','optimizer','lr']});config['data_sha256']='fixed'
    p=tmp_path/'train/config.json';p.parent.mkdir();p.write_text(json.dumps(config))
    validate_reused(plan) # Legacy config has no momentum field.
    config['seed']=43;p.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='seed'):validate_reused(plan)


def test_dependency_failures_do_not_silently_wait(tmp_path):
    ev=tmp_path/'baseline/evaluations/step_001306/summary.json'
    ev.parent.mkdir(parents=True)
    diag=tmp_path/'diagnostic/summary.json';diag.parent.mkdir()
    paths=[str(ev),str(diag)]
    assert pending_dependencies(paths)==paths
    (tmp_path/'baseline/exit_code').write_text('1\n')
    with pytest.raises(RuntimeError,match='baseline'):pending_dependencies(paths)
    (tmp_path/'baseline/exit_code').write_text('0\n');ev.write_text('{}')
    assert pending_dependencies(paths)==[str(diag)]
    (diag.parent/'exit_code').write_text('143\n')
    with pytest.raises(RuntimeError,match='diagnostic'):pending_dependencies(paths)
