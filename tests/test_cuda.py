"""Small CUDA checks can run before the full checkpoint finishes downloading."""
import copy

import pytest
import torch

from raven_mezo.estimators import train_batch, mezo_sgd_update
from raven_mezo.model import loss_sum

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('mode', ['full', 'truncated', 'mezo', 'hybrid'])
def test_cuda_gradient_paths(model, batch, mode):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = model.cuda()
    batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    reference = copy.deepcopy(model) if mode in ('full', 'truncated') else None
    result = train_batch(model, [batch], mode, 0, 12345)
    assert result['loss'] > 0
    if mode == 'mezo':
        mezo_sgd_update(model, result, 1e-5)
        assert all(p.grad is None for p in model.parameters())
    else:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if reference is not None:
        e, _ = reference.prelude(batch['ids'])
        s0 = reference.initial_state(e, batch['seeds'], batch['lengths'])
        output = reference.raven(batch['ids'], input_states=s0, labels=batch['labels'],
                                 num_steps=(0,4) if mode == 'full' else (3,1))
        output.loss.backward()
        for p, q in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=2e-6)
    assert all(torch.isfinite(p).all() for p in model.parameters())
