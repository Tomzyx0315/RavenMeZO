"""Fixed-checkpoint loop geometry: finite-difference JVP + exact VJP for GGN.

Only disposable probes are applied; parameters restore from exact CPU snapshots.
The GGN is J^T (diag(p)-p p^T) J / answer_tokens, not empirical Fisher.
Each reported matrix uses the whole fixed diagnostic dataset, not per-example ranks.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from raven_mezo.data import collate, fingerprint, load_rows
from .model import PairModel, SOURCES


class LoopModel(nn.Module):
    def __init__(self, pair, loops, recompute=True):
        super().__init__()
        if pair.family != 'recurrent' or loops < 1:
            raise ValueError('Expected a recurrent model and positive loop count')
        self.pair, self.loops, self.recompute = pair, loops, recompute

    def block(self, block, state, freqs, index):
        if self.recompute and torch.is_grad_enabled():
            return checkpoint(block, state, freqs, index, None, None, use_reentrant=False)
        return block(state, freqs, index, None, None)

    def forward(self, batch):
        inner = self.pair.inner
        r = inner.raven
        if r.config.test_time_noise != 0:
            raise ValueError('Per-loop injected noise is unsupported')
        e = r.transformer.wte(batch['ids']) * r.emb_scale
        positions = torch.arange(e.shape[1], device=e.device).unsqueeze(0)
        freqs = r.rotary_emb(e, positions)
        for i, block in enumerate(r.transformer.prelude):
            e = self.block(block, e, freqs, i)
        state = inner.initial_state(e, batch['seeds'], batch['lengths'])
        npre, ncore = len(r.transformer.prelude), len(r.transformer.core_block)
        for iteration in range(self.loops):
            state = r.transformer.adapter(torch.cat([state, e], dim=-1))
            for j, block in enumerate(r.transformer.core_block):
                state = self.block(block, state, freqs, npre + iteration*ncore + j)
        for i, block in enumerate(r.transformer.coda):
            state = self.block(block, state, freqs, -i-1)
        hidden = r.transformer.ln_f(state)
        return r.lm_head(hidden[batch['labels'] != -100])


def dot(a, b):
    return sum(float((a[k]*b[k]).sum(dtype=torch.float64)) for k in a)


def normalized(a):
    scale = math.sqrt(dot(a, a))
    if not math.isfinite(scale) or scale == 0:
        raise FloatingPointError('Invalid direction norm')
    return {k: v/scale for k, v in a.items()}


def residual_norm(a, b, scale):
    return math.sqrt(sum(float((a[k]-scale*b[k]).square().sum(dtype=torch.float64)) for k in a))


class Geometry:
    def __init__(self, model, batches):
        self.model, self.batches = model, batches
        self.params = dict(model.named_parameters())
        self.original = {k: p.detach().cpu().clone() for k, p in self.params.items()}
        self.count = sum(int((b['labels'] != -100).sum()) for b in batches)
        if self.count == 0:
            raise ValueError('No target tokens')
        self.scope = list(self.params)
        self.base_logits = []

    def labels(self, batch):
        return batch['labels'][batch['labels'] != -100]

    def loss(self, logits, batch):
        return F.cross_entropy(logits.double(), self.labels(batch), reduction='sum') / self.count

    def prepare(self):
        self.model.zero_grad(set_to_none=True)
        total = 0.
        self.base_logits = []
        for b in self.batches:
            logits = self.model(b)
            self.base_logits.append(logits.detach().cpu())
            loss = self.loss(logits, b)
            total += float(loss.detach())
            loss.backward()
        self.gradient = self.cpu_gradient()
        self.model.zero_grad(set_to_none=True)
        self.base = total
        return total

    def set_scope(self, scope):
        self.model.zero_grad(set_to_none=True)
        if scope == 'all':
            names = list(self.params)
        elif scope == 'loop':
            selected = {id(p) for p in self.model.pair.inner.shared_parameters()}
            names = [k for k, p in self.params.items() if id(p) in selected]
        else:
            raise ValueError(scope)
        self.scope = names
        for k, p in self.params.items():
            p.requires_grad_(k in names)

    def cpu_gradient(self):
        return {k: (self.params[k].grad.detach().cpu().clone() if self.params[k].grad is not None
                    else torch.zeros_like(self.original[k])) for k in self.scope}

    def random_vector(self, seed):
        values = {}
        for name in self.scope:
            p = self.params[name]
            # Name-based streams pair shared coordinates across scopes and loop counts.
            offset = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little')
            gen = torch.Generator(device=p.device).manual_seed((seed+offset) % (2**63-1))
            values[name] = torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=gen).cpu()
        return values

    @torch.no_grad()
    def restore(self):
        for name in self.scope:
            self.params[name].copy_(self.original[name])

    @contextmanager
    def perturbed(self, vector, scale):
        try:
            with torch.no_grad():
                for name in self.scope:
                    p = self.params[name]
                    p.copy_(self.original[name])
                    p.add_(vector[name].to(p.device), alpha=scale)
            yield
        finally:
            self.restore()

    @torch.no_grad()
    def objective(self, vector=None, scale=0.):
        if vector is None:
            return sum(float(self.loss(self.model(b), b)) for b in self.batches)
        with self.perturbed(vector, scale):
            return self.objective()

    @torch.no_grad()
    def pair(self, vector, scale, weights=False):
        """Directional GGN quadratic; optionally return C Jv for a subsequent VJP."""
        positive, plus, minus, q = [], 0., 0., 0.
        cotangents = []
        with self.perturbed(vector, scale):
            for b in self.batches:
                logits = self.model(b)
                plus += float(self.loss(logits, b))
                positive.append(logits.cpu())
        with self.perturbed(vector, -scale):
            for b, pos, baseline in zip(self.batches, positive, self.base_logits, strict=True):
                logits = self.model(b)
                minus += float(self.loss(logits, b))
                jv = (pos.to(logits.device).double()-logits.double())/(2*scale)
                prob = baseline.to(logits.device).double().softmax(-1)
                centered = jv-(prob*jv).sum(-1, keepdim=True)
                q += float((prob*centered.square()).sum()/self.count)
                if weights:
                    cotangents.append((prob*centered/self.count).to(logits.dtype).cpu())
        result = dict(scale=scale, plus=plus, minus=minus,
                      derivative=(plus-minus)/(2*scale), ggn_quadratic=q,
                      hessian_quadratic=(plus+minus-2*self.base)/(scale*scale))
        if not all(math.isfinite(x) for x in result.values()):
            raise FloatingPointError(result)
        return result, cotangents

    def matvec(self, vector, scale):
        info, weights = self.pair(vector, scale, weights=True)
        self.model.zero_grad(set_to_none=True)
        for b, w in zip(self.batches, weights, strict=True):
            logits = self.model(b)
            logits.backward(w.to(logits.device))
        result = self.cpu_gradient()
        self.model.zero_grad(set_to_none=True)
        return result, info

    def assert_restored(self):
        self.restore()
        if not all(torch.equal(p.detach().cpu(), self.original[k]) for k, p in self.params.items()):
            raise RuntimeError('Model weights differ from the original snapshot')
        loss = self.objective()
        if abs(loss-self.base) > 1e-7:
            raise RuntimeError(f'Restored objective differs: {loss} vs {self.base}')
        return loss


def power_iteration(engine, record, iterations, radius, seed, tolerance=.02, initial_radius=None):
    vector = normalized(engine.random_vector(seed))
    previous = None
    converged = False
    history = []
    for i in range(iterations):
        started = time.monotonic()
        # A unit random vector has ~1/sqrt(d) coordinates. Use a larger first
        # radius so its FP32 logit difference is resolvable; subsequent vectors
        # concentrate on curved directions and use the small unit-vector radius.
        h = max(radius, initial_radius or radius) if i == 0 else radius
        product, measure = engine.matvec(vector, h)
        value = dot(vector, product)
        length = math.sqrt(dot(product, product))
        residual = residual_norm(product, vector, value)/max(length, 1e-30)
        agreement = abs(value-measure['ggn_quadratic'])/max(abs(value), 1e-30)
        change = None if previous is None else abs(value-previous)/max(abs(value), 1e-30)
        row = dict(event='power', iteration=i, eigenvalue=value, relative_residual=residual,
                   relative_change=change, jvp_vjp_relative_difference=agreement,
                   seconds=time.monotonic()-started, **measure)
        record(row)
        history.append(row)
        if not math.isfinite(length) or value <= 0 or length == 0:
            raise FloatingPointError('Invalid positive-semidefinite GGN product')
        if i >= 5 and residual < tolerance and change < .001:
            converged = True
            break
        if i < iterations-1:
            vector = {k: v/length for k, v in product.items()}
        previous = value
        del product
    checks = [engine.pair(vector, h)[0] for h in [radius/2, radius, radius*2]]
    record(dict(event='power_scale_check', values=checks))
    return dict(lambda_max_estimate=value, converged=converged,
                relative_residual=residual, iterations=len(history), scale_checks=checks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--loops', type=int, required=True)
    p.add_argument('--examples', type=int, default=32)
    p.add_argument('--directions', type=int, default=32)
    p.add_argument('--scale-check-directions', type=int, default=8)
    p.add_argument('--power-iterations', type=int, default=24)
    p.add_argument('--trace-epsilon', type=float, default=1e-4)
    p.add_argument('--power-radius', type=float, default=1e-4)
    p.add_argument('--probe-lr', type=float, default=1e-5)
    p.add_argument('--scopes', nargs='+', choices=['all','loop'], default=['all','loop'])
    args = p.parse_args()
    if min(args.loops,args.examples,args.directions,args.power_iterations) < 1:
        p.error('Counts must be positive')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if (root/'measurements.jsonl').exists():
        raise ValueError('Use a fresh output directory; prior diagnostic results are immutable')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = LoopModel(PairModel.load('recurrent', args.model_dir), args.loops).cuda().eval()
    data = Path(args.data_dir)
    manifest = json.loads((data/'manifest.json').read_text())
    rows = load_rows(data/'train.jsonl')
    chosen = random.Random(20261129).sample(rows, args.examples)
    batches = [collate([r], 'cuda:0', manifest['pad_id'], 23817, 0) for r in chosen]
    config = dict(vars(args), source={k:v for k,v in SOURCES['recurrent'].items() if k!='files'},
                  ids=[r['id'] for r in chosen], target_tokens=sum(int((b['labels']!=-100).sum()) for b in batches),
                  state_seed=23817, data_sha256=fingerprint(data),
                  matrix='GGN of token-mean answer CE over the entire fixed diagnostic sample',
                  method='Central finite-difference logit JVP, exact base-point VJP; CPU direction/weight snapshots',
                  precision='FP32 model; FP64 softmax, CE and curvature reductions; TF32 off',
                  trace_distribution='Gaussian with unit coordinate variance',
                  power_direction='unit Euclidean norm', activation_recompute='per transformer block',
                  torch_version=torch.__version__, device=torch.cuda.get_device_name(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  started_at=datetime.now().astimezone().isoformat())
    (root/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    def record(row):
        row = dict(time=datetime.now().astimezone().isoformat(), **row)
        with (root/'measurements.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        print(json.dumps(row, allow_nan=False), flush=True)
    engine = Geometry(model, batches)
    record(dict(event='start', loops=args.loops))
    baseline = engine.prepare()
    record(dict(event='baseline', loss=baseline, parameters=sum(p.numel() for p in model.parameters())))
    summaries = {}
    for scope in args.scopes:
        engine.set_scope(scope)
        grad = {k:engine.gradient[k] for k in engine.scope}
        g2 = dot(grad, grad)
        dim = sum(engine.params[k].numel() for k in engine.scope)
        def log(row):
            record(dict(scope=scope, **row))
        log(dict(event='scope', parameters=dim, gradient_norm=math.sqrt(g2)))
        fo = []
        for factor in [1e-5,3e-5,1e-4]:
            measure, _ = engine.pair(grad, factor)
            measure.update(gradient_hessian_rayleigh=measure['hessian_quadratic']/g2,
                           gradient_ggn_rayleigh=measure['ggn_quadratic']/g2)
            fo.append(measure)
        log(dict(event='gradient_curvature', values=fo))
        traces, htraces, slopes, updates = [], [], [], []
        for i in range(args.directions):
            started = time.monotonic()
            seed = 12345 + 1000003*i
            vector = engine.random_vector(seed)
            exact = dot(grad, vector)
            v2 = dot(vector, vector)
            measure, _ = engine.pair(vector, args.trace_epsilon)
            traces.append(measure['ggn_quadratic'])
            htraces.append(measure['hessian_quadratic'])
            slopes.append(dict(exact=exact, measured=measure['derivative']))
            log(dict(event='trace', direction=i, seed=seed, vector_norm_squared=v2,
                     exact_directional_derivative=exact, seconds=time.monotonic()-started, **measure))
            if i < args.scale_check_directions:
                checks = [engine.pair(vector, eps)[0] for eps in [3e-5,3e-4,1e-3]]
                c = checks[-1]['derivative']
                scale = args.probe_lr*c
                plus = engine.objective(vector, scale)
                minus = engine.objective(vector, -scale)
                update = dict(direction=i, coefficient=c, exact_directional_derivative=exact,
                              estimated_grad_norm=abs(c)*math.sqrt(v2),
                              relative_gradient_error=math.sqrt(max(0.,c*c*v2-2*c*exact+g2)/g2),
                              linear_change=-args.probe_lr*c*exact,
                              actual_change=minus-baseline, symmetric_cost=(plus+minus-2*baseline)/2,
                              lr=args.probe_lr, probe_epsilon=1e-3)
                updates.append(update)
                log(dict(event='scale_and_update', scales=checks, **update))
            del vector
        top = power_iteration(engine, log, args.power_iterations, args.power_radius, 81723,
                              initial_radius=args.trace_epsilon*math.sqrt(dim))
        trace = statistics.mean(traces)
        stderr = statistics.stdev(traces)/math.sqrt(len(traces)) if len(traces)>1 else None
        kappa = fo[0]['gradient_hessian_rayleigh']
        result = dict(loss=baseline, parameters=dim, gradient_norm=math.sqrt(g2),
                      ggn_trace=trace, ggn_trace_standard_error=stderr,
                      effective_rank_estimate=trace/top['lambda_max_estimate'],
                      ggn_power=top, gradient_curvature=fo,
                      signed_hessian_trace_fd=statistics.mean(htraces),
                      hessian_Q_proxy=2+statistics.mean(htraces)/kappa if kappa>0 else None,
                      fd_directional_relative_rmse=math.sqrt(sum((x['measured']-x['exact'])**2 for x in slopes)/sum(x['exact']**2 for x in slopes)),
                      zo_updates=updates, weights_restored_exactly=True,
                      restored_loss=engine.assert_restored(),
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      interpretation='Finite-difference GGN proxy, not a certified neighborhood Hessian upper bound; inspect power convergence and scale checks')
        summaries[scope] = result
        (root/f'{scope}_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        log(dict(event='scope_complete', effective_rank=result['effective_rank_estimate'],
                 power_converged=top['converged'], peak_allocated_gib=result['peak_allocated_gib']))
    (root/'summary.json').write_text(json.dumps(dict(loops=args.loops, scopes=summaries), indent=2)+'\n')
    record(dict(event='complete'))


if __name__ == '__main__':
    main()
