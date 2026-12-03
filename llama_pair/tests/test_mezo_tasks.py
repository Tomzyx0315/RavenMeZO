import copy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from llama_pair.tests.test_pair import toy
from llama_pair.model import checkpoint_blocks
from llama_pair.mezo_tasks.core import encode,prompt,qa_score,truncate
from llama_pair.mezo_tasks.prepare import split_indices
from llama_pair.mezo_tasks.objective import TaskModel,batch,fo_step,zo_step,indices,validate
from llama_pair.mezo_tasks.acceptance import toy_rows
from llama_pair.mezo_tasks.evaluate import generate,collect
from llama_pair.mezo_tasks.queue import grid,pending_stage,resume_ready
from llama_pair.mezo_tasks.train import prune_checkpoints
from llama_pair.mezo_tasks.checkpointing import save_checkpoint,check_resume_config,wait_for_io
from llama_pair.train import mezo_batch
from llama_pair.sweep import write_json
from raven_mezo.estimators import probes,seed_for,mezo_sgd_update


@pytest.fixture(autouse=True)
def one_thread():torch.set_num_threads(1)


def model(family):return TaskModel(family,toy(family).inner).eval()


class CharTokenizer:
    add_bos_token=True
    def encode(self,text,add_special_tokens=True):
        return ([1] if add_special_tokens else [])+[ord(c)+3 for c in text]


def test_official_split_and_held_out_boundaries():
    result=split_indices(67349,872)
    assert [len(result[k]) for k in ('train','dev','test')]==[1000,500,872]
    assert not set(result['train'])&set(result['dev'])
    assert result['train']==np.random.RandomState(0).permutation(67349).tolist()[:1000]
    assert len(split_indices(87599,10570)['test'])==1000
    with pytest.raises(ValueError):split_indices(1499,872)


def test_prompts_answer_mask_newline_and_truncation():
    tokenizer=CharTokenizer()
    raw=dict(sentence=' Nice film. ',label=1)
    row=encode('sst2',raw,tokenizer,7)
    assert prompt('sst2',raw)=='Nice film. It was'
    for option,answer in zip(row['options'],[' terrible',' great']):
        active=[x for x in option['labels'] if x!=-100]
        assert active==tokenizer.encode(answer,False)
        assert option['ids'][0]==1 and option['labels'][-1]==ord(answer[-1])+3
    raw=dict(title='T',context='c'*100,question=' Q? ',answers={'text':['answer','other']})
    row=encode('squad',raw,tokenizer,9,max_length=100)
    assert row['answers']==['answer','other']
    assert [x for x in row['labels'] if x!=-100]==tokenizer.encode(' answer\n',False)
    assert row['left_truncated'] and row['ids'][0]==1 and len(row['ids'])==49
    assert len(row['prompt_ids'])==50 and row['prompt'].endswith('Question: Q?\nAnswer:')
    assert truncate([1,2,3,4],3,True)==[1,3,4]


def test_squad_official_normalization_and_best_reference():
    assert qa_score(' The Cat!\n',['a cat','dog'])==dict(em=1.,f1=1.)
    assert qa_score('red cat',['cat dog','red cat'])==dict(em=1.,f1=1.)
    assert qa_score('red cat',['cat'])==dict(em=0.,f1=2/3)
    assert qa_score('',['a'])==dict(em=1.,f1=0.)


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_candidate_objective_matches_full_logits_and_all_gradients(family):
    actual=model(family);ref=copy.deepcopy(actual)
    row=toy_rows('sst2')[1]
    # Exercise candidate length normalization with unequal target lengths.
    row['options'][1]=dict(ids=[1,4,7,9],labels=[-100,-100,9,10],answer_tokens=2)
    b,_=batch('sst2',row,'cpu',0,23817)
    logits=ref(b['ids'],b['seeds'],b['lengths'])
    mask=b['labels']!=-100
    token=F.cross_entropy(logits.flatten(0,1),b['labels'].flatten(),ignore_index=-100,reduction='none').reshape(mask.shape)
    scores=(-token.sum(1)/mask.sum(1)).reshape(1,2)
    expected=F.cross_entropy(scores,b['target'],reduction='sum')
    loss=actual(**b)
    torch.testing.assert_close(loss,expected)
    torch.testing.assert_close(actual(**{k:v for k,v in b.items() if k!='target'},scores_only=True),scores)
    assert b['seeds'][0]==b['seeds'][1] and b['lengths']==[4,4]
    loss.backward();expected.backward()
    for p,q in zip(actual.parameters(),ref.parameters(),strict=True):
        assert p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad,q.grad,rtol=2e-4,atol=2e-6)


@pytest.mark.parametrize('family',['dense','recurrent'])
@pytest.mark.parametrize('task',['sst2','squad'])
def test_checkpointing_and_fo_update_preserve_objective(family,task):
    actual=model(family).train();ref=copy.deepcopy(actual)
    checkpoint_blocks(actual)
    assert list(actual.state_dict())==list(ref.state_dict())
    rows=toy_rows(task)
    if task=='squad':rows[-1]['labels']=[-100,-100,-100,2]
    batches=[batch(task,r,'cpu',0,23817) for r in rows]
    opt=torch.optim.Adam(actual.parameters(),lr=1e-4)
    other=torch.optim.Adam(ref.parameters(),lr=1e-4)
    count=sum(n for _,n in batches)
    expected=sum(ref(**b)/count for b,_ in batches)
    expected.backward();torch.nn.utils.clip_grad_norm_(ref.parameters(),1.);other.step()
    result=fo_step(actual,batches,opt)
    assert result['objective_units']==count
    assert result['loss']==pytest.approx(float(expected),rel=1e-5)
    for p,q in zip(actual.parameters(),ref.parameters(),strict=True):
        torch.testing.assert_close(p,q,rtol=2e-4,atol=3e-6)
    result=validate(actual,task,rows,0,'cpu')
    assert result['examples']==4 and result['objective_units']==count


@pytest.mark.parametrize('family',['dense','recurrent'])
@pytest.mark.parametrize('task',['sst2','squad'])
def test_mezo_one_global_direction_matches_summed_loss(family,task):
    actual=model(family);ref=copy.deepcopy(actual)
    batches=[batch(task,r,'cpu',0,23817,4) for r in toy_rows(task)]
    count=sum(n for _,n in batches);seed=seed_for(12345,4)
    with torch.no_grad():
        with probes(list(ref.parameters()),seed,1e-2) as minus:
            positive=sum(ref(**b).double()/count for b,_ in batches)
            minus();negative=sum(ref(**b).double()/count for b,_ in batches)
        coefficient=float((positive-negative)/2e-2)
        mezo_sgd_update(ref,dict(zo_coefficient=coefficient,zo_direction_seed=seed),1e-4)
    info=zo_step(actual,batches,4,1e-4,epsilon=1e-2)
    assert info['zo_direction_seed']==seed
    assert info['zo_coefficient']==pytest.approx(coefficient,abs=1e-7)
    for p,q in zip(actual.parameters(),ref.parameters(),strict=True):
        torch.testing.assert_close(p,q,rtol=1e-6,atol=1e-7)
        assert p.grad is None


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_squad_matches_previously_audited_mezo(family):
    actual=model(family);ref=copy.deepcopy(actual)
    rows=toy_rows('squad');rows[-1]['labels']=[-100,-100,-100,2]
    batches=[batch('squad',r,'cpu',0,23817,4) for r in rows]
    a=zo_step(actual,batches,4,1e-4,epsilon=1e-2)
    b=mezo_batch(ref,[x for x,_ in batches],4,1e-4,12345,1e-2)
    assert a['zo_coefficient']==pytest.approx(b['zo_coefficient'],abs=1e-6)
    for p,q in zip(actual.parameters(),ref.parameters(),strict=True):torch.testing.assert_close(p,q)


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_greedy_cache_and_newline_stop(family):
    net=model(family)
    a=generate(net,[1,3,4],123,-1,-2,5)
    b=generate(net,[1,3,4],123,-1,-2,5,use_cache=False)
    assert a==b and len(a[0])==5
    assert generate(net,[1,3,4],123,-1,a[0][0],5)==([a[0][0]],'newline')


def test_partial_batches_do_not_repeat_or_omit_epoch_examples():
    epoch=[indices(1000,16,42,i) for i in range(63)]
    assert len(epoch[-1])==8 and sorted(sum(epoch,[]))==list(range(1000))
    assert indices(1000,16,42,63)!=epoch[0]
    assert len(indices(1000,8,42,124))==8


def test_grid_and_stage_barriers():
    jobs=grid()
    assert len(jobs)==35 and len({j['id'] for j in jobs})==35
    assert [sum(j['stage']==s for j in jobs) for s in range(5)]==[1,2,14,2,16]
    assert pending_stage(jobs,[])==0
    launched=[dict(id=jobs[0]['id'],status='completed')]
    assert pending_stage(jobs,launched)==1
    launched.append(dict(id=jobs[1]['id'],status='launched'))
    assert pending_stage(jobs,launched)==1


def test_retention_keeps_best_latest_and_incomplete(tmp_path):
    for i in range(1,5):
        p=tmp_path/f'step_{i:06d}';p.mkdir()
        if i!=4:(p/'complete.json').write_text('{}')
    unrelated=tmp_path/'other';unrelated.mkdir()
    prune_checkpoints(tmp_path,{'step_000001','step_000003'})
    assert sorted(x.name for x in tmp_path.iterdir())==['other','step_000001','step_000003','step_000004']


def test_collection_requires_complete_matching_shards(tmp_path):
    for rank in range(2):
        write_json(tmp_path/f'config_rank{rank}.json',dict(rank=rank,world_size=2,examples=2,task='sst2'))
        write_json(tmp_path/f'complete_rank{rank}.json',dict(examples=1))
        (tmp_path/f'predictions_rank{rank}.jsonl').write_text('{"id":'+str(rank)+',"accuracy":1}\n')
    assert collect(tmp_path)['accuracy']==1.
    (tmp_path/'complete_rank1.json').unlink()
    with pytest.raises(ValueError,match='Incomplete'):collect(tmp_path)


def test_resume_only_allows_recorded_code_change():
    old=dict(lr=1e-5,seed=42,code_hashes={'train':'before'})
    new=dict(old,code_hashes={'train':'after'})
    with pytest.raises(ValueError,match='Unapproved'):check_resume_config(old,new)
    check_resume_config(old,new,[old['code_hashes']])
    with pytest.raises(ValueError,match='experiment'):check_resume_config(old,dict(new,lr=3e-6),[old['code_hashes']])
    with pytest.raises(ValueError,match='experiment'):check_resume_config(old,dict(new,seed=43),[old['code_hashes']])


def test_resume_dispatch_requires_validated_exact_checkpoint(tmp_path):
    job=dict(resume=True,resume_step=500,resume_checkpoint=str(tmp_path/'step_000500'),resume_validation=str(tmp_path/'verified.json'))
    assert resume_ready({}) and not resume_ready(job)
    write_json(tmp_path/'verified.json',dict(status='passed',step=500,checkpoint=job['resume_checkpoint']))
    assert resume_ready(job)
    write_json(tmp_path/'verified.json',dict(status='passed',step=499,checkpoint=job['resume_checkpoint']))
    with pytest.raises(ValueError,match='wrong step'):resume_ready(job)


def test_io_wait_never_uses_default_gpu_group(monkeypatch):
    import llama_pair.mezo_tasks.checkpointing as checkpointing
    group=object();calls=[]
    monkeypatch.setattr(checkpointing.dist,'get_backend',lambda g:'gloo')
    monkeypatch.setattr(checkpointing.dist,'barrier',lambda **kw:calls.append(kw))
    wait_for_io(None);wait_for_io(group)
    assert calls==[{'group':group}]
    monkeypatch.setattr(checkpointing.dist,'get_backend',lambda g:'nccl')
    with pytest.raises(ValueError,match='CPU'):wait_for_io(group)


@pytest.mark.parametrize('family',['dense','recurrent'])
def test_checkpoint_restores_weights_and_adam_history(tmp_path,family):
    net=model(family);ref=copy.deepcopy(net)
    optimizer=torch.optim.Adam(net.parameters(),lr=1e-4)
    reference=torch.optim.Adam(ref.parameters(),lr=1e-4)
    batches=[batch('sst2',r,'cpu',0,23817) for r in toy_rows('sst2')]
    fo_step(net,batches,optimizer);fo_step(ref,batches,reference)
    config=dict(seed=42)
    save_checkpoint(tmp_path,net,optimizer,config,1,0,1)
    with torch.no_grad():
        for p in net.parameters():p.add_(0.5)
    optimizer.state.clear()
    stored=torch.load(tmp_path/'step_000001/model.pt',weights_only=False)
    net.load_state_dict(stored['model'])
    optimizer.load_state_dict(torch.load(tmp_path/'step_000001/optimizer_rank000.pt',weights_only=False))
    fo_step(net,batches,optimizer);fo_step(ref,batches,reference)
    for p,q in zip(net.parameters(),ref.parameters(),strict=True):torch.testing.assert_close(p,q,rtol=0,atol=0)
    assert stored['config']==config and stored['completed_steps']==1
    assert (tmp_path/'latest.txt').read_text().strip()=='step_000001'
    with pytest.raises(ValueError,match='overwrite'):save_checkpoint(tmp_path,net,optimizer,config,1,0,1)
    with pytest.raises(ValueError,match='I/O'):save_checkpoint(tmp_path,net,optimizer,config,2,0,2)
