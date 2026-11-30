"""Summarize paired local measurements without treating a curvature proxy as rank."""
import argparse
import json
import math
import statistics
from pathlib import Path


def mean(xs):
    return statistics.mean(xs)


def summarize(path):
    rows=[json.loads(line) for line in (path/'measurements.jsonl').read_text().splitlines()]
    config=json.loads((path/'config.json').read_text())
    assert rows[-1]['event']=='complete'
    assert (path/'exit_code').read_text().strip()=='0'
    ds=[r for r in rows if r['event']=='direction']
    result={'label':config['label'],'directions':len(ds),'batches':[],
            'mean_linear_change':mean(r['predicted_linear_change'] for r in ds),
            'mean_curvature_cost':mean(r['symmetric_curvature_cost'] for r in ds),
            'mean_actual_change':mean(r['actual_change'] for r in ds),
            'descent_count':sum(r['actual_change']<0 for r in ds),
            'median_estimate_norm':statistics.median(r['estimate_norm'] for r in ds),
            'median_relative_gradient_error':statistics.median(r['relative_gradient_error'] for r in ds),
            'fd_relative_rmse':{},'peak_memory_gib':rows[-1]['peak_memory_gib']}
    result['curvature_to_signal']=result['mean_curvature_cost']/(-result['mean_linear_change'])
    result['quadratic_prediction_relative_rmse']=math.sqrt(sum((r['quadratic_prediction']-r['actual_change'])**2 for r in ds)/sum(r['actual_change']**2 for r in ds))
    for j in [0,1]:
        result['fd_relative_rmse'][str(ds[0]['fd'][j]['scale'])]=math.sqrt(sum((r['fd'][j]['derivative']-r['exact_directional_derivative'])**2 for r in ds)/sum(r['exact_directional_derivative']**2 for r in ds))
    for b in [r for r in rows if r['event']=='batch']:
        sub=[r for r in ds if r['step']==b['step']]
        fo=[r for r in rows if r['event']=='fo' and r['step']==b['step']]
        restored=next(r for r in rows if r['event']=='restored' and r['step']==b['step'])
        assert restored['bitwise_weights'] and restored['loss']==b['loss']
        # Use the two larger FO displacements to expose scale sensitivity.
        reference=next(r for r in fo if r['scale']==1e-4)
        random_rayleigh=mean(r['fd'][1]['curvature']/r['direction_norm']**2 for r in sub)
        trace_proxy=mean(r['fd'][1]['curvature'] for r in sub)
        result['batches'].append(dict(step=b['step'], ids=b['ids'], loss=b['loss'],
            gradient_norm=b['gradient_norm'], repeat_difference=b['repeat_difference'],
            gradient_rayleigh_by_scale={str(r['scale']):r['gradient_rayleigh'] for r in fo},
            random_unit_direction_mean_rayleigh=random_rayleigh,
            random_to_gradient_curvature=random_rayleigh/reference['gradient_rayleigh'],
            trace_over_gradient_curvature_proxy=trace_proxy/reference['gradient_rayleigh'],
            median_relative_gradient_error=statistics.median(r['relative_gradient_error'] for r in sub),
            mean_actual_change=mean(r['actual_change'] for r in sub),
            mean_linear_change=mean(r['predicted_linear_change'] for r in sub),
            mean_curvature_cost=mean(r['symmetric_curvature_cost'] for r in sub),
            fo_actual_change_at_peak_lr=fo[0]['actual_descent_change'],
            weights_restored_exactly=True))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    args=p.parse_args()
    root=Path(args.root)
    result={'method':'Two fixed training batches of 16 examples; 16 Gaussian directions per batch; exact FO directional derivative and finite-difference curvature; hypothetical SGD LR=1e-5.',
            'scope':'Local empirical evidence for anisotropic curvature; not a measurement or proof of the paper\'s neighborhood Hessian upper-bound effective rank. No checkpoint was trained or overwritten.',
            'runs':{label:summarize(root/label) for label in ['initial','full','mezo']}}
    (root/'curvature_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
