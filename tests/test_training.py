import copy
import json
import sys

import pytest
import torch

from raven_mezo import train


@pytest.mark.parametrize('mode', ['full', 'truncated', 'mezo', 'hybrid'])
def test_train_checkpoint_resume_identical(model, tmp_path, monkeypatch, mode):
    base = copy.deepcopy(model.state_dict())
    def load(_):
        replica = copy.deepcopy(model)
        replica.load_state_dict(base)
        return replica
    monkeypatch.setattr(train.FourLoopRaven, 'load', load)
    data = tmp_path/'data'
    data.mkdir()
    rows = [dict(id=i, ids=[1, 3, 4], labels=[-100, 4, 2], question='Q',
                 answer='#### 2', prompt_ids=[1, 3]) for i in range(5)]
    for split in ('train', 'dev', 'test'):
        (data/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (data/'manifest.json').write_text(json.dumps(dict(pad_id=0, eos_id=2)))
    common = ['train', '--mode', mode, '--device', 'cpu', '--data-dir', str(data),
              '--steps', '2', '--batch-size', '2', '--eval-every', '1', '--generation-samples', '0',
              '--save-every', '1', '--keep-checkpoints', '2']
    root = tmp_path/'original'
    monkeypatch.setattr(sys, 'argv', common+['--output', str(root)])
    train.main()
    resumed = tmp_path/'resumed'
    monkeypatch.setattr(sys, 'argv', common+['--output', str(resumed), '--resume', str(root/'step_000001.pt')])
    train.main()
    a = torch.load(root/'step_000002.pt', weights_only=False)
    b = torch.load(resumed/'step_000002.pt', weights_only=False)
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
    assert b['completed_steps'] == 2


def test_full_and_truncated_have_prelude_gradient(model):
    from raven_mezo.estimators import train_batch
    batch = dict(ids=torch.tensor([[1, 3, 4]]), labels=torch.tensor([[-100, 4, 2]]), seeds=[1], lengths=[3])
    for mode in ['full', 'truncated', 'hybrid']:
        train_batch(model, [batch], mode, 0, 1)
        assert model.raven.transformer.wte.weight.grad.norm() > 0
