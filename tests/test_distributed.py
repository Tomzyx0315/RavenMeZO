"""Two CPU ranks vs one rank on the same global optimizer batch."""
import copy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from raven_mezo.estimators import train_batch


def worker(rank, init_file, output, model, batch, mode):
    torch.set_num_threads(1)
    model = copy.deepcopy(model)  # Spawned CPU tensors otherwise share storage across ranks.
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)
    local = {k: v[rank:rank+1] for k, v in batch.items()}
    info = train_batch(model, [local], mode, 3, 51)
    gradients = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                 for p in model.parameters()]
    torch.save((info, gradients), Path(output)/f'rank{rank}.pt')
    dist.destroy_process_group()


@pytest.mark.parametrize('mode', ['full', 'truncated', 'hybrid', 'mezo'])
def test_global_batch_estimator(model, batch, tmp_path, mode):
    reference = copy.deepcopy(model)
    expected = train_batch(reference, [batch], mode, 3, 51)
    mp.spawn(worker, args=(str(tmp_path/'init'), str(tmp_path), model, batch, mode), nprocs=2, join=True)
    for rank in range(2):
        info, gradients = torch.load(tmp_path/f'rank{rank}.pt', weights_only=False)
        assert info['loss'] == pytest.approx(expected['loss'], rel=1e-5)
        assert info['zo_coefficient'] == pytest.approx(expected['zo_coefficient'], rel=0.005, abs=5e-4)
        if mode != 'mezo':
            for got, p in zip(gradients, reference.parameters()):
                torch.testing.assert_close(got, p.grad, rtol=0.01, atol=3e-4)
