"""Paired, disposable local MeZO probes; never saves modified model weights.

Uses exact FO gradients and symmetric loss differences, not double backward.
All parameter probes restore an exact GPU snapshot, including on exceptions.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import collate, indices_for_step, load_rows
from .estimators import directions, seed_for
from .model import FourLoopRaven


def tensor_dot(a, b):
    return float((a * b).sum(dtype=torch.float64))


class LocalProbe:
    def __init__(self, model, batches):
        self.model = model
        self.params = list(model.parameters())
        self.batches = batches
        self.count = sum(int((b['labels'] != -100).sum()) for b in batches)
        self.saved = None

    def objective(self, backward=False):
        total = 0.0
        for b in self.batches:
            with torch.set_grad_enabled(backward):
                logits = self.model(b['ids'], b['seeds'], b['lengths'])
                # Sum per-token FP32 CE in FP64 to reduce cancellation in probes.
                terms = F.cross_entropy(logits.flatten(0, 1), b['labels'].flatten(),
                                        ignore_index=-100, reduction='none')
                loss = terms.sum(dtype=torch.float64) / self.count
                if backward:
                    loss.backward()
                total += float(loss.detach())
        return total

    def prepare(self):
        self.model.zero_grad(set_to_none=True)
        baseline = self.objective(backward=True)
        self.g2 = sum(tensor_dot(p.grad, p.grad) for p in self.params if p.grad is not None)
        self.saved = [p.detach().clone() for p in self.params]
        return baseline

    @torch.no_grad()
    def restore(self):
        for p, value in zip(self.params, self.saved, strict=True):
            p.copy_(value)

    @torch.no_grad()
    def at(self, seed=0, z_scale=0.0, g_scale=0.0):
        try:
            self.restore()
            if z_scale:
                for p, z in zip(self.params, directions(self.params, seed), strict=True):
                    p.add_(z, alpha=z_scale)
            if g_scale:
                for p in self.params:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=g_scale)
            return self.objective()
        finally:
            self.restore()

    def moments(self, seed):
        dot, z2 = 0.0, 0.0
        for p, z in zip(self.params, directions(self.params, seed), strict=True):
            z2 += tensor_dot(z, z)
            if p.grad is not None:
                dot += tensor_dot(p.grad, z)
        return dot, z2


def pair_summary(base, plus, minus, scale):
    return dict(scale=scale, plus=plus, minus=minus,
                derivative=(plus-minus)/(2*scale),
                curvature=(plus+minus-2*base)/(scale*scale),
                symmetric_cost=(plus+minus-2*base)/2,
                actual_descent_change=minus-base)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', required=True)
    p.add_argument('--checkpoint')
    p.add_argument('--label', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--batch-steps', type=int, nargs='+', default=[0, 100])
    p.add_argument('--directions', type=int, default=16)
    p.add_argument('--epsilon', type=float, default=1e-3)
    p.add_argument('--small-epsilon', type=float, default=1e-4)
    p.add_argument('--lr', type=float, default=1e-5)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    journal = out/'measurements.jsonl'
    if journal.exists():
        raise ValueError('Output already contains measurements')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = FourLoopRaven.load(args.model_dir)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'], strict=True)
        del state
    model = model.cuda().eval()
    data = Path(args.data_dir)
    rows = load_rows(data/'train.jsonl')
    meta = json.loads((data/'manifest.json').read_text())
    config = dict(vars(args), torch_version=torch.__version__, cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(), parameters=sum(p.numel() for p in model.parameters()),
                  precision='FP32 parameters/forward; FP64 loss and dot-product reductions',
                  objective='Token-mean CE on fixed training batch; fixed s0; 4 loops',
                  lr_interpretation='Diagnostic hypothetical update at original peak LR, not final-step LR',
                  curvature_method='Symmetric finite differences, multiple scales; not a Hessian effective-rank measurement')
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    def record(row):
        with journal.open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        print(json.dumps(row, allow_nan=False), flush=True)
    record(dict(event='start', label=args.label))
    for step in args.batch_steps:
        chosen = [rows[i] for i in indices_for_step(len(rows), args.batch_size, 42, step)]
        batches = [collate([r], 'cuda', meta['pad_id'], 23817, step) for r in chosen]
        probe = LocalProbe(model, batches)
        base = probe.prepare()
        repeat = probe.at()
        norm = math.sqrt(probe.g2)
        record(dict(event='batch', step=step, ids=[r['id'] for r in chosen], target_tokens=probe.count,
                    loss=base, repeat_loss=repeat, repeat_difference=repeat-base, gradient_norm=norm))
        for scale in [1e-5, 1e-4, 3e-4]:
            plus = probe.at(g_scale=scale)
            minus = probe.at(g_scale=-scale)
            measure = pair_summary(base, plus, minus, scale)
            record(dict(event='fo', step=step, gradient_rayleigh=measure['curvature']/probe.g2, **measure))
        for k in range(args.directions):
            started = time.monotonic()
            seed = seed_for(12345, step + k*7919)
            exact, z2 = probe.moments(seed)
            measurements = []
            for eps in [args.epsilon, args.small_epsilon]:
                plus = probe.at(seed=seed, z_scale=eps)
                minus = probe.at(seed=seed, z_scale=-eps)
                measurements.append(pair_summary(base, plus, minus, eps))
            c = measurements[0]['derivative']
            hat2 = c*c*z2
            signal = c*exact
            err2 = max(0.0, hat2 - 2*signal + probe.g2)
            update_plus = probe.at(seed=seed, z_scale=args.lr*c)
            update_minus = probe.at(seed=seed, z_scale=-args.lr*c)
            # Component of the actual estimator orthogonal to the true gradient.
            parallel = signal/probe.g2
            orth_plus = probe.at(seed=seed, z_scale=args.lr*c, g_scale=-args.lr*parallel)
            orth_minus = probe.at(seed=seed, z_scale=-args.lr*c, g_scale=args.lr*parallel)
            second = (update_plus+update_minus-2*base)/2
            orth_second = (orth_plus+orth_minus-2*base)/2
            orth2 = max(0.0, hat2-signal*signal/probe.g2)
            record(dict(event='direction', step=step, direction=k, seed=seed,
                        exact_directional_derivative=exact, direction_norm=math.sqrt(z2),
                        fd=measurements, estimate_norm=math.sqrt(hat2), true_gradient_norm=norm,
                        relative_gradient_error=math.sqrt(err2/probe.g2),
                        gradient_dot_estimate=signal,
                        cosine=signal/(norm*math.sqrt(hat2)) if hat2 else None,
                        predicted_linear_change=-args.lr*signal,
                        actual_change=update_minus-base, ascent_change=update_plus-base,
                        symmetric_curvature_cost=second,
                        quadratic_prediction=-args.lr*signal+second,
                        update_norm=args.lr*math.sqrt(hat2),
                        orthogonal_norm_fraction=math.sqrt(orth2/hat2) if hat2 else None,
                        orthogonal_plus_change=orth_plus-base, orthogonal_minus_change=orth_minus-base,
                        orthogonal_curvature_cost=orth_second,
                        update_rayleigh=2*second/(args.lr*args.lr*hat2) if hat2 else None,
                        orthogonal_rayleigh=2*orth_second/(args.lr*args.lr*orth2) if orth2 else None,
                        seconds=time.monotonic()-started))
        probe.restore()
        final = probe.objective()
        restored = all(torch.equal(p, b) for p, b in zip(probe.params, probe.saved, strict=True))
        record(dict(event='restored', step=step, loss=final, baseline=base, bitwise_weights=restored))
        assert restored and abs(final-base)<1e-6
        del probe
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    record(dict(event='complete', peak_memory_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__ == '__main__':
    main()
