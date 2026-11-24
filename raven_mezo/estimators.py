"""One Gaussian direction per GLOBAL optimizer batch, shared by all ranks/microbatches."""
from contextlib import contextmanager
import math

import torch
import torch.distributed as dist

from .model import loss_sum


def seed_for(seed, step, stream=0):
    return (seed + 1_000_003 * step + 97_409 * stream) % (2**63 - 1)


def directions(parameters, seed):
    generators = {}
    for p in parameters:
        key = str(p.device)
        if key not in generators:
            generators[key] = torch.Generator(device=p.device).manual_seed(seed)
        yield torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=generators[key])


@torch.no_grad()
def perturb(parameters, seed, scale):
    for p, z in zip(parameters, directions(parameters, seed), strict=True):
        p.add_(z, alpha=scale)


@contextmanager
def probes(parameters, seed, epsilon):
    """MeZO's seed-replayed in-place perturbations; restore even on exceptions.

    FP32 addition/subtraction has ordinary rounding error, as in upstream MeZO.
    No full-model backup or full direction tensor is retained.
    """
    offset = 0
    try:
        perturb(parameters, seed, epsilon)
        offset = 1
        def minus():
            nonlocal offset
            if offset != 1:
                raise RuntimeError("minus must be called exactly once")
            perturb(parameters, seed, -2 * epsilon)
            offset = -1
        yield minus
    finally:
        if offset:
            perturb(parameters, seed, -offset * epsilon)


def sum_across_ranks(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


@torch.no_grad()
def sync_gradients(parameters):
    # Losses were normalized by GLOBAL token count, so SUM (not mean) is correct.
    for p in parameters:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        sum_across_ranks(p.grad)


def norm(parameters):
    return math.sqrt(sum(float(p.grad.float().square().sum())
                         for p in parameters if p.grad is not None))


def train_batch(model, batches, mode, step, zo_seed, epsilon=1e-3,
                zo_lambda=1.0, norm_ratio=None):
    """Fill .grad, except MeZO returns a seed/coefficient for a streaming SGD update.

    Hybrid estimates d <stopgrad(dL/ds3), s3(theta; stopgrad(e), s0)> / dtheta.
    It restores the sum of the first THREE shared-parameter contributions.
    The early prelude contribution is intentionally not estimated.
    """
    if mode not in ("full", "truncated", "mezo", "hybrid"):
        raise ValueError(mode)
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be positive and finite")
    if not math.isfinite(zo_lambda) or (norm_ratio is not None and (norm_ratio < 0 or not math.isfinite(norm_ratio))):
        raise ValueError("Invalid ZO mixing coefficient")
    params = list(model.parameters())
    if any(p.dtype != torch.float32 for p in params):
        raise ValueError("Use FP32 master parameters for finite differences.")
    model.zero_grad(set_to_none=True)
    device = params[0].device
    count = torch.tensor(sum(int((b['labels'] != -100).sum()) for b in batches), device=device, dtype=torch.float64)
    sum_across_ranks(count)
    if count <= 0:
        raise ValueError("No supervised answer tokens in this batch")
    seed = seed_for(zo_seed, step)
    coefficient = torch.zeros((), device=device, dtype=torch.float64)
    total_loss = torch.zeros_like(coefficient)
    shared = model.shared_parameters()
    for b in batches:
        if mode == "mezo":
            with torch.no_grad(), probes(params, seed, epsilon) as minus:
                plus_loss = loss_sum(model(b['ids'], b['seeds'], b['lengths']), b['labels']).double() / count
                minus()
                minus_loss = loss_sum(model(b['ids'], b['seeds'], b['lengths']), b['labels']).double() / count
            coefficient += (plus_loss - minus_loss) / (2 * epsilon)
            total_loss += (plus_loss + minus_loss) / 2
        elif mode == "hybrid" and zo_lambda != 0 and norm_ratio != 0:
            e, freqs = model.prelude(b['ids'])
            s0 = model.initial_state(e, b['seeds'], b['lengths'])
            with torch.no_grad():
                s3 = model.prefix(e.detach(), s0, freqs)
            boundary = s3.detach().requires_grad_()
            logits = model.coda(model.loop(e, boundary, freqs, 3), freqs)
            loss = loss_sum(logits, b['labels']) / count.to(logits.dtype)
            loss.backward()
            v = boundary.grad.detach()
            total_loss += loss.detach().double()
            # Backward has finished before modifying shared weights.
            del logits, loss, boundary
            e = e.detach()
            with torch.no_grad(), probes(shared, seed, epsilon) as minus:
                plus = model.prefix(e, s0, freqs)
                minus()
                negative = model.prefix(e, s0, freqs)
                # Subtract states first to avoid cancellation between large scalar objectives.
                coefficient += ((plus - negative).double() * v.double()).sum() / (2 * epsilon)
            del plus, negative, e, v, s3, s0
        else:
            logits = model(b['ids'], b['seeds'], b['lengths'], truncated=(mode != 'full'))
            loss = loss_sum(logits, b['labels']) / count.to(logits.dtype)
            loss.backward()
            total_loss += loss.detach().double()
            del logits, loss
    sum_across_ranks(total_loss)
    sum_across_ranks(coefficient)
    if not torch.isfinite(total_loss) or not torch.isfinite(coefficient):
        raise FloatingPointError("Non-finite loss/directional derivative; no update applied")
    info = {'loss': float(total_loss), 'loss_kind': 'probe_mean' if mode == 'mezo' else 'unperturbed',
            'target_tokens': int(count), 'zo_coefficient': float(coefficient), 'zo_direction_seed': seed}
    if mode == 'mezo':
        return info
    sync_gradients(params)
    fo_norm = norm(shared)
    info['shared_fo_norm'] = fo_norm
    if mode == 'hybrid':
        direction_norm = math.sqrt(sum(float(z.float().square().sum()) for z in directions(shared, seed)))
        raw_norm = abs(float(coefficient)) * direction_norm
        scale = zo_lambda
        if norm_ratio is not None:
            scale *= norm_ratio * fo_norm / max(raw_norm, 1e-30)
        with torch.no_grad():
            for p, z in zip(shared, directions(shared, seed), strict=True):
                p.grad.add_(z, alpha=scale * float(coefficient))
        info.update(zo_raw_norm=raw_norm, zo_scale=scale, zo_added_norm=abs(scale)*raw_norm)
    return info


@torch.no_grad()
def mezo_sgd_update(model, info, lr, weight_decay=0):
    # No .grad buffers or Adam states: retain the memory property of MeZO.
    params = list(model.parameters())
    for p, z in zip(params, directions(params, info['zo_direction_seed']), strict=True):
        p.mul_(1 - lr * weight_decay)
        p.add_(z, alpha=-lr * info['zo_coefficient'])
