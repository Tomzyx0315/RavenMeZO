"""APIGen fixed-checkpoint GGN and disposable one-step descent diagnostics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.utils.checkpoint import checkpoint

from llama_pair.model import PairModel
from llama_pair.loop_geometry import LoopModel,dot,normalized
from llama_pair.loop_geometry_exact import ExactGeometry,exact_power,project_out,trace_statistics
from raven_mezo.data import collate,fingerprint,load_rows
from raven_mezo.estimators import directions
from llama_pair.apigen.evaluate import load_finetuned
from llama_pair.sweep import write_json,now


class RecomputeBlock(nn.Module):
    def __init__(self,inner):
        super().__init__();self.inner=inner

    def forward(self,*args,**kwargs):
        if torch.is_grad_enabled():
            return checkpoint(self.inner,*args,use_reentrant=False,**kwargs)
        return self.inner(*args,**kwargs)


class DenseLogits(nn.Module):
    def __init__(self,pair,recompute=True):
        super().__init__();self.pair=pair
        if recompute:
            layers=pair.inner.model.layers
            for i in range(len(layers)):layers[i]=RecomputeBlock(layers[i])

    def forward(self,b):
        hidden=self.pair.inner.model(input_ids=b['ids'],use_cache=False).last_hidden_state
        return self.pair.inner.lm_head(hidden[b['labels']!=-100])


def measured_model(pair):
    return (LoopModel(pair,4,recompute=True) if pair.family=='recurrent' else DenseLogits(pair)).eval()


@torch.no_grad()
def objective_on(model,batches):
    count=sum(int((b['labels']!=-100).sum()) for b in batches)
    if not count:raise ValueError('Empty diagnostic objective')
    return sum(float(F.cross_entropy(model(b).double(),b['labels'][b['labels']!=-100],reduction='sum')/count)
               for b in batches)


def stream_vector(engine,seed):
    # Same full-model, device-local seed replay used by the actual MeZO trainer.
    params=list(engine.params.values())
    return {name:z.cpu() for name,z in zip(engine.params,directions(params,seed),strict=True)}


def finite_coefficient(engine,vector,epsilon):
    plus=engine.objective(vector,epsilon);minus=engine.objective(vector,-epsilon)
    return dict(epsilon=epsilon,plus=plus,minus=minus,coefficient=(plus-minus)/(2*epsilon))


def disposable_step(engine,heldout,vector,coefficient,lr,slope,quadratic,heldout_base):
    """Every probe starts from the exact same parameters and restores on failure."""
    with engine.perturbed(vector,-lr*coefficient):
        train=objective_on(engine.model,engine.batches)
        dev=objective_on(engine.model,heldout)
    finite=math.isfinite(train) and math.isfinite(dev)
    return dict(lr=lr,coefficient=coefficient,status='finite' if finite else 'nonfinite_loss',
                train_loss=train if math.isfinite(train) else None,
                dev_loss=dev if math.isfinite(dev) else None,
                train_decrease=engine.base-train if math.isfinite(train) else None,
                dev_decrease=heldout_base-dev if math.isfinite(dev) else None,
                first_order_predicted_decrease=lr*coefficient*slope,
                ggn_predicted_decrease=lr*coefficient*slope-.5*lr*lr*coefficient*coefficient*quadratic,
                update_l2=abs(lr*coefficient)*math.sqrt(dot(vector,vector)))


def curvature_and_steps(engine,heldout,settings,record):
    gradient=engine.gradient;g2=dot(gradient,gradient)
    if g2<=0:raise FloatingPointError('Zero gradient at diagnostic point')
    ginfo,_=engine.directional(gradient)
    gquad=ginfo['ggn_quadratic'];kappa=gquad/g2
    heldout_base=objective_on(engine.model,heldout)
    rows=[]
    def emit(row):rows.append(row);record(row)
    for lr in settings['fo_step_lrs']:
        emit(dict(event='single_step',method='fo_sgd',direction=None,
                  **disposable_step(engine,heldout,gradient,1.,lr,g2,gquad,heldout_base)))
    # Actual loss curvature along the unit gradient. These are FD diagnostics,
    # kept separate from the exact-AD GGN spectrum and never called exact HVPs.
    unit=normalized(gradient);curvatures=[]
    for radius in settings['gradient_radii']:
        plus=engine.objective(unit,radius);minus=engine.objective(unit,-radius)
        row=dict(event='gradient_loss_curvature',radius=radius,plus=plus,minus=minus,
                 finite_difference_hessian_rayleigh=(plus+minus-2*engine.base)/(radius*radius))
        curvatures.append(row);record(row)
    del unit
    fd_audits=[]
    for i in range(settings['step_directions']):
        seed=41137+1000003*i;z=stream_vector(engine,seed)
        info,_=engine.directional(z);exact=dot(gradient,z)
        if abs(info['derivative']-exact)>1e-3*max(abs(exact),math.sqrt(g2)*.01):
            raise RuntimeError('One-step direction forward/reverse AD mismatch')
        estimates=[dict(method='zo_exact_directional',coefficient=exact)]
        for eps in settings['step_epsilons']:
            finite=finite_coefficient(engine,z,eps)
            row=dict(event='step_fd_audit',direction=i,seed=seed,exact_coefficient=exact,**finite)
            fd_audits.append(row);record(row)
            estimates.append(dict(method=f'mezo_eps_{eps:g}',coefficient=finite['coefficient']))
        for estimate in estimates:
            for lr in settings['zo_step_lrs']:
                emit(dict(event='single_step',direction=i,seed=seed,method=estimate['method'],
                          **disposable_step(engine,heldout,z,estimate['coefficient'],lr,exact,
                                            info['ggn_quadratic'],heldout_base)))
        del z
    aggregates=[]
    for method,lr in sorted({(r['method'],r['lr']) for r in rows}):
        group=[r for r in rows if r['method']==method and r['lr']==lr]
        item=dict(method=method,lr=lr,directions=len(group),nonfinite=sum(r['status']!='finite' for r in group))
        for key in ['train_decrease','dev_decrease','ggn_predicted_decrease']:
            values=[r[key] for r in group if r[key] is not None]
            item[key]=dict(mean=statistics.mean(values) if values else None,
                           standard_error=statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else None,
                           positive_fraction=sum(v>0 for v in values)/len(values) if values else None)
        aggregates.append(item)
    fd_summary=[]
    for eps in settings['step_epsilons']:
        selected=[x for x in fd_audits if x['epsilon']==eps]
        fd_summary.append(dict(epsilon=eps,relative_rmse=math.sqrt(
            sum((x['coefficient']-x['exact_coefficient'])**2 for x in selected)/
            max(1e-30,sum(x['exact_coefficient']**2 for x in selected)))))
    return dict(gradient_norm=math.sqrt(g2),gradient_ggn_rayleigh=kappa,
                heldout_loss=heldout_base,gradient_loss_curvature=curvatures,
                single_steps=aggregates,fd_error=fd_summary)


def spectrum(engine,settings,record,root):
    audits=[]
    for i in range(4):
        z=engine.random_vector(75221+1000003*i);info,_=engine.directional(z)
        exact=dot(engine.gradient,z)
        audits.append(dict(exact=exact,**info));record(dict(event='ad_audit',direction=i,exact=exact,**info))
        del z
    ad_error=math.sqrt(sum((r['derivative']-r['exact'])**2 for r in audits)/max(1e-30,sum(r['exact']**2 for r in audits)))
    if ad_error>1e-3 or max(r['primal_max_abs_error'] for r in audits)>1e-4:
        raise RuntimeError('Forward/reverse derivative validation failed')
    starts=[];best_vector=None;best=None
    for i in range(2):
        v,top=exact_power(engine,record,settings['power_iterations'],81723+104729*i,tolerance=.005)
        starts.append(top)
        if best is None or top['lambda_max_estimate']>best['lambda_max_estimate']:
            best_vector,best=v,top
        del v
    spread=(max(t['lambda_max_estimate'] for t in starts)-min(t['lambda_max_estimate'] for t in starts))/best['lambda_max_estimate']
    torch.save(best_vector,Path(root)/'top_direction.pt')
    info,_=engine.directional(best_vector);norm2=dot(best_vector,best_vector)
    known=info['ggn_quadratic']/norm2
    top_contrib=[x/norm2 for x in info['example_ggn_contributions']]
    values=[];slopes=[];contributions=[0.]*len(engine.batches)
    for i in range(settings['max_trace_probes']):
        z=engine.random_vector(93301+1000003*i);v=project_out(z,best_vector);del z
        info,_=engine.directional(v);exact=dot(engine.gradient,v)
        if info['primal_max_abs_error']>1e-4:raise RuntimeError('Forward AD changed primal outputs')
        values.append(info['ggn_quadratic']);slopes.append((exact,info['derivative']))
        contributions=[a+b for a,b in zip(contributions,info['example_ggn_contributions'],strict=True)]
        record(dict(event='trace',direction=i,exact=exact,**info));del v
        stats=trace_statistics(values,known)
        if len(values)>=settings['min_trace_probes'] and len(values)%16==0 and stats['standard_error']/stats['estimate']<=.025:break
    trace_error=math.sqrt(sum((a-b)**2 for a,b in slopes)/max(1e-30,sum(a*a for a,b in slopes)))
    if trace_error>1e-3:raise RuntimeError('Trace forward/reverse derivative validation failed')
    accepted=all(t['converged'] for t in starts) and spread<.01 and stats['standard_error']/stats['estimate']<=.025
    return dict(trace=stats,lambda_max_estimate=best['lambda_max_estimate'],power_starts=starts,
                power_start_relative_spread=spread,effective_rank_estimate=stats['estimate']/best['lambda_max_estimate'],
                rank_trace_mc_interval=[v/best['lambda_max_estimate'] for v in stats['normal_approx_95_interval']],
                spectral_checks_passed=accepted,forward_reverse_relative_rmse=ad_error,
                trace_forward_reverse_relative_rmse=trace_error,top_example_contributions=top_contrib,
                trace_example_estimates=[a/len(values)+b for a,b in zip(contributions,top_contrib,strict=True)])


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(16*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True)
    p.add_argument('--job',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preflight',action='store_true');a=p.parse_args()
    from .geometry_queue import code_hashes
    plan=json.loads((a.study/'plan.json').read_text())
    if code_hashes()!=plan['code_hashes']:raise ValueError('Code differs from fixed geometry plan')
    job=next(x for x in plan['jobs'] if x['id']==a.job);root=a.output
    if (root/'measurements.jsonl').exists():raise ValueError('Use a new output directory')
    root.mkdir(parents=True,exist_ok=True)
    data=Path(plan['data_storage'])
    if fingerprint(data)!=plan['data_sha256']:raise ValueError('Dataset changed')
    manifest=json.loads((data/'manifest.json').read_text());sample=plan['sample']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(0);device=torch.device('cuda:0')
    batches={}
    for split in ['train','dev']:
        rows=load_rows(data/f'{split}.jsonl');chosen=[rows[i] for i in sample[split]['indices']]
        if [r['id'] for r in chosen]!=sample[split]['ids']:raise ValueError('Sample changed')
        batches[split]=[collate([r],device,manifest['pad_id'],23817 if split=='train' else 98412,0) for r in chosen]
    pair=PairModel.load(job['family'],Path(plan['base_storage'])/'models'/job['family']).to(device).eval()
    cp_info=None
    if job['checkpoint']:
        cp_info=load_finetuned(pair,job['checkpoint'],data,job['family'])
        if cp_info['completed_steps']!=job['completed_steps']:raise ValueError('Wrong checkpoint step')
        cp_info['model_sha256']=file_sha256(Path(job['checkpoint'])/'model.pt')
    config=dict(job=job,sample=sample,settings=plan['settings'],checkpoint=cp_info,
                code_hashes=plan['code_hashes'],data_sha256=plan['data_sha256'],torch_version=torch.__version__,
                precision='FP32 weights/tangents; FP64 CE and curvature reductions; TF32 off',
                matrix='Pointwise all-parameter GGN of the 32-example answer-token mean CE',
                started_at=now())
    write_json(root/'config.json',config)
    def record(row):
        row=dict(time=now(),**row)
        with (root/'measurements.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    with sdpa_kernel(SDPBackend.MATH):
        with torch.no_grad():
            b=batches['train'][0]
            expected=float(pair(b['ids'],b['seeds'],b['lengths'],b['labels'])/(b['labels']!=-100).sum())
        model=measured_model(pair);del pair
        if abs(objective_on(model,[b])-expected)>1e-5:raise RuntimeError('Diagnostic forward differs from training model')
        engine=ExactGeometry(model,batches['train']);baseline=engine.prepare();engine.set_scope('all')
        record(dict(event='baseline',loss=baseline,target_tokens=engine.count))
        if a.preflight:
            z=stream_vector(engine,12345);product,info=engine.matvec(z)
            exact=dot(engine.gradient,z);q=dot(z,product)
            assert abs(info['derivative']-exact)<=1e-3*max(abs(exact),1e-10)
            assert abs(info['ggn_quadratic']-q)<=1e-3*max(abs(q),1e-10)
            heldout=objective_on(model,batches['dev'])
            probe=disposable_step(engine,batches['dev'],z,exact,1e-7,exact,q,heldout)
            if probe['status']!='finite':raise RuntimeError('Nonfinite preflight loss')
            result=dict(status='passed',loss=baseline,jvp_vjp=info,step=probe,
                        restored_loss=engine.assert_restored(),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        else:
            spectral=spectrum(engine,plan['settings'],record,root)
            steps=curvature_and_steps(engine,batches['dev'],plan['settings'],record)
            result=dict(loss=baseline,**spectral,**steps,
                        ggn_Q_proxy=2+spectral['trace']['estimate']/steps['gradient_ggn_rayleigh'],
                        restored_loss=engine.assert_restored(),weights_restored_exactly=True,
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                        interpretation='Pointwise GGN proxy; no neighborhood-Hessian guarantee. Trace interval is conditional on fixed data and estimated eigenvalue.')
        write_json(root/'summary.json',result);record(dict(event='complete',preflight=a.preflight))


if __name__=='__main__':main()
