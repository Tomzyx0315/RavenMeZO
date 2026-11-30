"""GGN measurements using forward AD JVPs and reverse AD VJPs (no finite differences).

The math SDPA backend is used consistently, including baseline/reverse passes.
All directions remain on CPU except during the no-grad forward-AD phase.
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
from torch.autograd import forward_ad
from torch.func import functional_call
from torch.nn.attention import sdpa_kernel, SDPBackend

from raven_mezo.data import collate, fingerprint, load_rows
from .model import PairModel, SOURCES
from .loop_geometry import Geometry, LoopModel, dot, normalized, residual_norm


class ExactGeometry(Geometry):
    @contextmanager
    def dual_parameters(self, vector):
        with torch.no_grad(), forward_ad.dual_level():
            duals = {k: forward_ad.make_dual(self.params[k], v.to(self.params[k].device))
                     for k, v in vector.items()}
            yield duals

    def directional(self, vector, weights=False):
        q, slope, max_logit_error = 0., 0., 0.
        cotangents, contributions = [], []
        with torch.no_grad(), self.dual_parameters(vector) as duals:
            for b, baseline in zip(self.batches, self.base_logits, strict=True):
                result = functional_call(self.model, duals, (b,), strict=False)
                primal, tangent = forward_ad.unpack_dual(result)
                if tangent is None:
                    raise RuntimeError('Missing forward AD tangent')
                prob = primal.double().softmax(-1)
                jv = tangent.double()
                centered = jv - (prob*jv).sum(-1, keepdim=True)
                contribution = float((prob*centered.square()).sum()/self.count)
                q += contribution
                contributions.append(contribution)
                target = jv.gather(-1, self.labels(b).unsqueeze(-1)).sum()
                slope += float(((prob*jv).sum()-target)/self.count)
                max_logit_error = max(max_logit_error, float((primal-baseline.to(primal.device)).abs().max()))
                if weights:
                    cotangents.append((prob*centered/self.count).to(primal.dtype).cpu())
        if not math.isfinite(q) or q < 0 or not math.isfinite(slope):
            raise FloatingPointError('Invalid exact directional measurement')
        return dict(ggn_quadratic=q, derivative=slope, primal_max_abs_error=max_logit_error,
                    example_ggn_contributions=contributions), cotangents

    def matvec(self, vector, scale=None):
        info, weights = self.directional(vector, weights=True)
        # Tangents have been released before gradients/activation recomputation.
        self.model.zero_grad(set_to_none=True)
        for b, w in zip(self.batches, weights, strict=True):
            self.model(b).backward(w.to(next(self.model.parameters()).device))
        result = self.cpu_gradient()
        self.model.zero_grad(set_to_none=True)
        return result, info


def exact_power(engine, record, iterations=64, seed=81723, tolerance=.005):
    vector = normalized(engine.random_vector(seed))
    previous, history, converged = None, [], False
    for i in range(iterations):
        started = time.monotonic()
        product, measure = engine.matvec(vector)
        value, length = dot(vector, product), math.sqrt(dot(product, product))
        if not math.isfinite(value) or value <= 0 or length == 0:
            raise FloatingPointError('Invalid PSD matrix product')
        residual = residual_norm(product, vector, value)/length
        agreement = abs(value-measure['ggn_quadratic'])/value
        change = None if previous is None else abs(value-previous)/value
        row = dict(event='power', seed=seed, iteration=i, eigenvalue=value,
                   relative_residual=residual, relative_change=change,
                   jvp_vjp_relative_difference=agreement,
                   seconds=time.monotonic()-started, **measure)
        record(row); history.append(row)
        if agreement > 1e-3 or measure['primal_max_abs_error'] > 1e-4:
            raise RuntimeError(f'JVP/VJP consistency failed: {row}')
        if i >= 5 and residual < tolerance and change < 1e-4:
            converged = True
            break
        if i < iterations-1:
            vector = {k: v/length for k, v in product.items()}
        previous = value
        del product
    return vector, dict(lambda_max_estimate=value, converged=converged,
                        relative_residual=residual, iterations=len(history),
                        seed=seed, max_adjoint_error=max(x['jvp_vjp_relative_difference'] for x in history))


def project_out(vector, unit):
    coefficient = dot(vector, unit)/dot(unit, unit)
    return {k: v-coefficient*unit[k] for k, v in vector.items()}


def trace_statistics(values, known):
    mean = known+statistics.mean(values)
    se = statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else None
    return dict(estimate=mean, standard_error=se,
                normal_approx_95_interval=[max(known,mean-1.96*se),mean+1.96*se] if se is not None else None,
                probes=len(values), known_component=known,
                residual_estimate=statistics.mean(values))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--loops', type=int, required=True)
    p.add_argument('--examples', type=int, default=32)
    p.add_argument('--sample-seed', type=int, default=20261129)
    p.add_argument('--exclude-example-indices', type=int, nargs='*', default=[])
    p.add_argument('--min-directions', type=int, default=64)
    p.add_argument('--max-directions', type=int, default=256)
    p.add_argument('--relative-trace-se', type=float, default=.025)
    p.add_argument('--power-iterations', type=int, default=64)
    p.add_argument('--power-starts', type=int, default=2)
    p.add_argument('--fd-check-directions', type=int, default=4)
    p.add_argument('--save-top-direction', action='store_true')
    p.add_argument('--fd-epsilons', nargs='+', type=float, default=[1e-6,3e-6,1e-5,3e-5,1e-4,1e-3])
    p.add_argument('--scopes', nargs='+', choices=['all','loop'], default=['all','loop'])
    args = p.parse_args()
    if min(args.loops,args.examples,args.min_directions,args.power_iterations,args.power_starts)<1 or args.max_directions<args.min_directions:
        p.error('Invalid counts')
    root = Path(args.output); root.mkdir(parents=True,exist_ok=True)
    if (root/'measurements.jsonl').exists():
        raise ValueError('Choose a fresh output directory')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model = LoopModel(PairModel.load('recurrent',args.model_dir),args.loops).cuda().eval()
    data=Path(args.data_dir); manifest=json.loads((data/'manifest.json').read_text())
    rows=load_rows(data/'train.jsonl')
    chosen=random.Random(args.sample_seed).sample(rows,args.examples)
    sampled_ids=[r['id'] for r in chosen]
    if any(i<0 or i>=len(chosen) for i in args.exclude_example_indices):
        p.error('Invalid excluded sample index')
    chosen=[r for i,r in enumerate(chosen) if i not in args.exclude_example_indices]
    if not chosen:
        p.error('Cannot exclude all examples')
    batches=[collate([r],'cuda:0',manifest['pad_id'],23817,0) for r in chosen]
    config=dict(vars(args),source={k:v for k,v in SOURCES['recurrent'].items() if k!='files'},
                ids=[r['id'] for r in chosen],sampled_ids_before_exclusion=sampled_ids,
                data_sha256=fingerprint(data),state_seed=23817,
                matrix='GGN of token-mean answer CE over the entire fixed diagnostic sample',
                dependencies_sha256={str(f.relative_to(Path(__file__).resolve().parents[1])):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__).with_name('loop_geometry.py'),Path(__file__).with_name('model.py'),Path(__file__).resolve().parents[1]/'raven_mezo/model.py']},
                method='Forward AD JVP + reverse AD VJP; math SDPA in all phases',
                precision='FP32 model/tangents; FP64 softmax and scalar reductions; TF32 off',
                trace='Gaussian probes projected orthogonal to an independent power direction; add its exact Rayleigh quotient',
                torch_version=torch.__version__,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                started_at=datetime.now().astimezone().isoformat())
    (root/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    def record(row):
        row=dict(time=datetime.now().astimezone().isoformat(),**row)
        with (root/'measurements.jsonl').open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    # A single backend avoids measuring one JVP and a different VJP implementation.
    with sdpa_kernel(SDPBackend.MATH):
        engine=ExactGeometry(model,batches)
        baseline=engine.prepare()
        record(dict(event='baseline',loss=baseline,target_tokens=engine.count))
        summaries={}
        for scope in args.scopes:
            engine.set_scope(scope)
            grad={k:engine.gradient[k] for k in engine.scope}; g2=dot(grad,grad)
            def log(row): record(dict(scope=scope,**row))
            log(dict(event='scope',parameters=sum(engine.params[k].numel() for k in engine.scope),gradient_norm=math.sqrt(g2)))
            # Independent directional-derivative audit, and FD comparisons kept as diagnostics only.
            audits=[]
            for i in range(max(4,args.fd_check_directions)):
                v=engine.random_vector(12345+1000003*i)
                info,_=engine.directional(v)
                expected=dot(grad,v)
                row=dict(event='direction_audit',direction=i,reverse_derivative=expected,**info)
                if i<args.fd_check_directions:
                    row['finite_differences']=[engine.pair(v,h)[0] for h in args.fd_epsilons]
                audits.append(row); log(row)
            audit_error=math.sqrt(sum((x['derivative']-x['reverse_derivative'])**2 for x in audits)/max(1e-30,sum(x['reverse_derivative']**2 for x in audits)))
            if audit_error>1e-3 or max(x['primal_max_abs_error'] for x in audits)>1e-4:
                raise RuntimeError(f'Forward/reverse AD audit failed: {audit_error}')
            del v
            starts=[]; best_vector=None; best=None
            for j in range(args.power_starts):
                vector,top=exact_power(engine,log,args.power_iterations,81723+104729*j)
                starts.append(top)
                if best is None or top['lambda_max_estimate']>best['lambda_max_estimate']:
                    best_vector,best=vector,top
                del vector
            values_top=[x['lambda_max_estimate'] for x in starts]
            top_spread=(max(values_top)-min(values_top))/max(values_top)
            # Save the final unit vector so follow-up spectral checks need not repeat power iteration.
            if args.save_top_direction:
                torch.save(best_vector,root/f'{scope}_top_direction.pt')
            top_info=engine.directional(best_vector)[0]
            top_norm_squared=dot(best_vector,best_vector)
            qtop=top_info['ggn_quadratic']/top_norm_squared
            trace_values=[]; trace_slopes=[]; example_sums=[0. for b in batches]
            for i in range(args.max_directions):
                started=time.monotonic()
                z=engine.random_vector(12345+1000003*i)
                v=project_out(z,best_vector); del z
                info,_=engine.directional(v)
                trace_values.append(info['ggn_quadratic'])
                example_sums=[a+b for a,b in zip(example_sums,info['example_ggn_contributions'],strict=True)]
                expected=dot(grad,v)
                trace_slopes.append((expected,info['derivative']))
                log(dict(event='deflated_trace',direction=i,reverse_derivative=expected,
                         seconds=time.monotonic()-started,**info))
                if info['primal_max_abs_error']>1e-4:
                    raise RuntimeError('JVP changed primal outputs')
                del v
                stats=trace_statistics(trace_values,qtop)
                if len(trace_values)>=args.min_directions and len(trace_values)%16==0 and stats['standard_error']/stats['estimate']<=args.relative_trace_se:
                    break
            gradient_info,_=engine.directional(grad)
            kappa=gradient_info['ggn_quadratic']/g2
            trace_ad_error=math.sqrt(sum((a-b)**2 for a,b in trace_slopes)/max(1e-30,sum(a*a for a,b in trace_slopes)))
            valid=all(x['converged'] for x in starts) and args.power_starts>=2 and top_spread<.01 and stats['standard_error']/stats['estimate']<=args.relative_trace_se and trace_ad_error<1e-3
            result=dict(loss=baseline,gradient_norm=math.sqrt(g2),trace=stats,power_starts=starts,
                        power_start_relative_spread=top_spread,lambda_max_estimate=best['lambda_max_estimate'],
                        effective_rank_estimate=stats['estimate']/best['lambda_max_estimate'],
                        rank_trace_mc_interval=[x/best['lambda_max_estimate'] for x in stats['normal_approx_95_interval']],
                        checks_passed=valid,forward_reverse_relative_rmse=audit_error,
                        trace_forward_reverse_relative_rmse=trace_ad_error,
                        top_direction_example_contributions=top_info['example_ggn_contributions'],
                        trace_example_estimates=[a/len(trace_values)+b/top_norm_squared for a,b in zip(example_sums,top_info['example_ggn_contributions'],strict=True)],
                        gradient_ggn_rayleigh=kappa,ggn_Q_proxy=2+stats['estimate']/kappa if kappa>0 else None,
                        restored_loss=engine.assert_restored(),weights_restored_exactly=True,
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                        interpretation='Pointwise GGN proxy. MC interval is conditional on sample and estimated top eigenvalue, not a population/theorem confidence bound.')
            summaries[scope]=result
            (root/f'{scope}_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            log(dict(event='scope_complete',**result))
            del best_vector
        (root/'summary.json').write_text(json.dumps(dict(loops=args.loops,scopes=summaries),indent=2)+'\n')
        record(dict(event='complete'))


if __name__=='__main__':
    main()
