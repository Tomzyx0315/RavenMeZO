import copy

import pytest
import torch

from raven_mezo.diagnose import diagnose
from raven_mezo.estimators import directions, mezo_sgd_update, probes, train_batch
from raven_mezo.model import loss_sum


def grad_vector(model):
    return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                      for p in model.parameters()])


def split(batch):
    return [{k: v[i:i+1] for k, v in batch.items()} for i in range(len(batch['seeds']))]


@pytest.mark.parametrize('truncated,schedule', [(False, (0, 4)), (True, (3, 1))])
def test_matches_upstream_forward_and_gradients(model, batch, truncated, schedule):
    reference = copy.deepcopy(model)
    e, _ = reference.prelude(batch['ids'])
    s0 = reference.initial_state(e, batch['seeds'], batch['lengths'])
    out = reference.raven(batch['ids'], input_states=s0, labels=batch['labels'], num_steps=schedule)
    ours = model(batch['ids'], batch['seeds'], batch['lengths'], truncated=truncated)
    torch.testing.assert_close(ours, out.logits, rtol=2e-5, atol=2e-6)
    (loss_sum(ours, batch['labels'])/(batch['labels'] != -100).sum()).backward()
    out.loss.backward()
    torch.testing.assert_close(grad_vector(model), grad_vector(reference), rtol=2e-4, atol=2e-6)


def test_exact_three_loop_gradient_decomposition(model, batch):
    result = diagnose(model, batch)
    assert result['decomposition_relative_error'] < 2e-5
    assert result['early_three_norm'] > 0
    assert len(result['state_vjp_norms']) == 4


def test_hybrid_directional_derivative_matches_exact_prefix_vjp(model, batch):
    shared = model.shared_parameters()
    e, freqs = model.prelude(batch['ids'])
    s0 = model.initial_state(e, batch['seeds'], batch['lengths'])
    s3 = model.prefix(e, s0, freqs)
    loss = loss_sum(model.coda(model.loop(e, s3, freqs, 3), freqs), batch['labels'])/(batch['labels'] != -100).sum()
    v, = torch.autograd.grad(loss, s3, retain_graph=True)
    exact = torch.autograd.grad((s3 * v.detach()).sum(), shared)
    info = train_batch(model, [batch], 'hybrid', 0, 12345, epsilon=1e-3)
    dot = sum((g*z).double().sum() for g, z in zip(exact, directions(shared, info['zo_direction_seed'])))
    assert info['zo_coefficient'] == pytest.approx(float(dot), rel=0.02, abs=2e-4)


@pytest.mark.parametrize('mode', ['full', 'truncated', 'hybrid', 'mezo'])
def test_accumulation_uses_one_global_direction_and_token_mean(model, batch, mode):
    other = copy.deepcopy(model)
    a = train_batch(model, [batch], mode, 7, 123, epsilon=1e-3)
    b = train_batch(other, split(batch), mode, 7, 123, epsilon=1e-3)
    assert a['zo_direction_seed'] == b['zo_direction_seed']
    assert a['loss'] == pytest.approx(b['loss'], rel=2e-5)
    if mode == 'mezo':
        assert a['zo_coefficient'] == pytest.approx(b['zo_coefficient'], rel=0.005, abs=5e-4)
        assert all(p.grad is None for p in model.parameters())
    else:
        torch.testing.assert_close(grad_vector(model), grad_vector(other), rtol=0.01, atol=3e-4)


def test_zero_hybrid_weight_equals_truncated(model, batch):
    other = copy.deepcopy(model)
    train_batch(model, [batch], 'hybrid', 0, 5, zo_lambda=0)
    train_batch(other, [batch], 'truncated', 0, 5)
    torch.testing.assert_close(grad_vector(model), grad_vector(other), rtol=0, atol=0)


def test_norm_matching_after_accumulation(model, batch):
    info = train_batch(model, split(batch), 'hybrid', 0, 6, norm_ratio=0.1)
    assert info['zo_added_norm'] == pytest.approx(0.1 * info['shared_fo_norm'])


def test_probe_restoration_on_exception(model):
    parameters = list(model.parameters())
    originals = [p.detach().clone() for p in parameters]
    with pytest.raises(RuntimeError):
        with probes(parameters, 7, 1e-3) as minus:
            minus()
            raise RuntimeError('abort')
    for p, old in zip(parameters, originals):
        torch.testing.assert_close(p, old, rtol=1e-6, atol=3e-8)


def test_mezo_streaming_update_matches_explicit_sgd(model, batch):
    info = train_batch(model, [batch], 'mezo', 0, 9)
    params = list(model.parameters())
    expected = [p.detach()*(1-1e-4*0.01)-1e-4*info['zo_coefficient']*z
                for p, z in zip(params, directions(params, info['zo_direction_seed']))]
    mezo_sgd_update(model, info, 1e-4, 0.01)
    for p, value in zip(params, expected):
        torch.testing.assert_close(p, value)


def test_state_seed_replay_and_right_padding(model, batch):
    e, _ = model.prelude(batch['ids'])
    s0 = model.initial_state(e, batch['seeds'], batch['lengths'])
    single = model.initial_state(e[1:2, :3], [456])
    torch.testing.assert_close(s0[1:2, :3], single, rtol=0, atol=0)
    assert not torch.equal(single, model.initial_state(e[1:2, :3], [457]))
    batched = model(batch['ids'], batch['seeds'], batch['lengths'])
    unpadded = model(batch['ids'][1:2, :3], [456])
    torch.testing.assert_close(batched[1:2, :3], unpadded, rtol=1e-5, atol=2e-6)
