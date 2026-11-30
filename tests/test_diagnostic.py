from decimal import Decimal

import torch

from raven_mezo.curvature_diagnostic import LocalProbe
from raven_mezo.rescore_completions import current_answer, extract_number, rescore


def test_current_problem_boundary():
    text='Therefore 48 shells.\n\n### Question: Car travels 100 km.\nAnswer: 50'
    assert extract_number(current_answer(text)) == Decimal(48)
    rows=[dict(output=text, correct=False, reference='48', prediction='50')]
    assert rescore(rows)['stopped_correct']==1
    assert current_answer('A question: why?\n#### 7')=='A question: why?\n#### 7'


def test_local_probe_exact_gradient_and_restoration(model, batch):
    model.eval()
    probe=LocalProbe(model,[batch])
    base=probe.prepare()
    exact,z2=probe.moments(123)
    eps=1e-3
    fd=(probe.at(seed=123,z_scale=eps)-probe.at(seed=123,z_scale=-eps))/(2*eps)
    assert abs(fd-exact)<0.02*max(1.0,abs(exact))
    assert z2>0
    assert all(torch.equal(p,v) for p,v in zip(probe.params,probe.saved))
    assert abs(probe.objective()-base)<1e-7


def test_evaluation_ignores_numbers_in_following_problem(model, monkeypatch):
    from raven_mezo import evaluate as evaluation
    monkeypatch.setattr(evaluation, 'generate_one', lambda *a, **kw: [3])
    class Tokenizer:
        def decode(self, *a, **kw):
            return 'Alan collected 48 shells.\n\n## Question: Speed?\nAnswer: 50'
    rows=[dict(id=1, ids=[1,3,4], labels=[-100,4,2], prompt_ids=[1,3], answer='#### 48')]
    metrics, predictions=evaluation.evaluate(model,rows,0,2,Tokenizer(),1)
    assert metrics['accuracy']==1.0
    assert metrics['scoring']=='next_question_v1'
    assert predictions[0]['prediction']=='48'
    assert predictions[0]['output'].endswith('50')
