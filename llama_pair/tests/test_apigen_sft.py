import copy
import json
from pathlib import Path

import pytest
import torch

from llama_pair.tests.test_pair import toy,batch
from llama_pair.model import checkpoint_blocks,SOURCES
from llama_pair.train import make_fo_optimizer
from llama_pair.apigen.evaluate import load_finetuned
from llama_pair.apigen.sweep import grid,setup_plan,training_command,validation_ready
from raven_mezo.data import fingerprint


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_recompute_preserves_full_gradients_and_checkpoint_keys(family):
    torch.set_num_threads(1)
    model=toy(family).train();reference=copy.deepcopy(model)
    checkpoint_blocks(model)
    b=batch();args=(b['ids'],b['seeds'],b['lengths'],b['labels'])
    loss=model(*args);expected=reference(*args)
    torch.testing.assert_close(loss,expected)
    loss.backward();expected.backward()
    torch.testing.assert_close(model.state_dict(),reference.state_dict())
    for p,q in zip(model.parameters(),reference.parameters(),strict=True):
        assert p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad,q.grad,rtol=1e-4,atol=2e-6)
    a=make_fo_optimizer(model,'adam',1e-4);b=make_fo_optimizer(reference,'adam',1e-4)
    assert type(a) is torch.optim.Adam
    a.step();b.step()
    torch.testing.assert_close(model.state_dict(),reference.state_dict(),rtol=1e-4,atol=2e-6)


def make_data(root):
    root.mkdir()
    (root/'manifest.json').write_text(json.dumps({'dataset':'Salesforce/xlam-function-calling-60k','stats':{'train':{'kept':58204},'dev':{'kept':512}}}))
    for split in ('train','dev','test'):(root/f'{split}.jsonl').write_text('{}\n')
    return root


def test_plan_pairs_four_learning_rates_and_checkpoint_schedule(tmp_path):
    data=make_data(tmp_path/'data')
    plan=setup_plan(tmp_path/'study',tmp_path/'base',data,1.)
    assert plan['shared']['total_steps']==3638
    assert plan['shared']['checkpoints']==[1819,3638]
    jobs=plan['jobs'];assert len(jobs)==len({j['id'] for j in jobs})==16
    for family in ('dense','recurrent'):
        for mode,opt,rates in [('full','adam',{1e-6,3e-6,1e-5,3e-5}),('mezo','sgd',{3e-7,1e-6,3e-6,1e-5})]:
            selected=[j for j in jobs if j['family']==family and j['mode']==mode]
            assert {j['lr'] for j in selected}==rates
            for job in selected:
                cmd=training_command(job,plan,tmp_path/'train')
                assert cmd[cmd.index('--optimizer')+1]==opt and cmd[cmd.index('--data-dir')+1]==str(data)
                assert ('--activation-checkpointing' in cmd)==(mode=='full')
                assert ('torch.distributed.run' in cmd)==(mode=='full')
                assert 'gsm8k' not in ' '.join(cmd)
    with pytest.raises(ValueError,match='already exists'):setup_plan(tmp_path/'study',tmp_path/'base',data,1.)


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_finetuned_loading_checks_data_family_and_step(tmp_path,family):
    data=make_data(tmp_path/'data');cp=tmp_path/'checkpoint';cp.mkdir()
    expected=toy(family)
    with torch.no_grad():next(expected.parameters()).add_(.01)
    source={k:v for k,v in SOURCES[family].items() if k!='files'}
    saved={'model':expected.state_dict(),'completed_steps':7,'config':{'family':family,'source':source,'data_sha256':fingerprint(data)}}
    torch.save(saved,cp/'model.pt');(cp/'complete.json').write_text('{"completed_steps":7}')
    loaded=toy(family);meta=load_finetuned(loaded,cp,data,family)
    assert meta['completed_steps']==7
    torch.testing.assert_close(loaded.state_dict(),expected.state_dict())
    (cp/'complete.json').write_text('{"completed_steps":8}')
    with pytest.raises(ValueError,match='marker'):load_finetuned(loaded,cp,data,family)
    (cp/'complete.json').write_text('{"completed_steps":7}')
    (data/'train.jsonl').write_text('{"changed":true}\n')
    with pytest.raises(ValueError,match='model/data'):load_finetuned(loaded,cp,data,family)


def test_queue_refuses_failed_or_stale_validation(tmp_path):
    plan={'code_hashes':{'test':'hash'}}
    assert len(validation_ready(tmp_path,plan))==6
    root=tmp_path/'setup/cpu_tests';root.mkdir(parents=True)
    (root/'exit_code').write_text('1')
    with pytest.raises(RuntimeError,match='Failed validation'):validation_ready(tmp_path,plan)
    (root/'exit_code').write_text('0');(root/'passed.json').write_text(json.dumps({'status':'passed','code_hashes':{}}))
    with pytest.raises(RuntimeError,match='code mismatch'):validation_ready(tmp_path,plan)
