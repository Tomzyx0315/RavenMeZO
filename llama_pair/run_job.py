"""One isolated, resumable acceptance -> training -> evaluation pipeline."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--family',choices=('dense','recurrent'),required=True)
    p.add_argument('--mode',choices=('full','mezo'),required=True)
    p.add_argument('--gpus',required=True)
    p.add_argument('--storage',required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--evaluate-only',action='store_true',
                   help='Resume evaluation from complete checkpoints without running training again')
    args=p.parse_args()
    if args.evaluate_only and not args.resume:
        p.error('--evaluate-only requires --resume')
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpus
    os.environ['HF_HUB_OFFLINE']='1'
    storage=Path(args.storage)
    root=storage/'runs'/f'{args.family}_{args.mode}'
    root.mkdir(parents=True,exist_ok=True)
    model=storage/'models'/args.family
    data=storage/'data/gsm8k'
    world=2 if args.mode=='full' else 1
    if len(args.gpus.split(','))!=world:
        raise ValueError('Unexpected GPU allocation')
    command=[sys.executable]
    if world>1:
        command+=['-m','torch.distributed.run','--standalone',f'--nproc_per_node={world}']
    common=['--family',args.family,'--model-dir',str(model),'--data-dir',str(data)]
    def status(phase,**kwargs):
        temp=root/'status.tmp'
        temp.write_text(json.dumps(dict(family=args.family,mode=args.mode,gpus=args.gpus,
                                       phase=phase,time=datetime.now().astimezone().isoformat(),**kwargs),indent=2)+'\n')
        temp.replace(root/'status.json')
    with (root/'run.log').open('a' if args.resume else 'x') as log:
        def run(cmd):
            log.write(json.dumps(cmd)+'\n')
            log.flush()
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        try:
            if not args.evaluate_only:
                status('acceptance')
                run(command+['-m','llama_pair.acceptance',*common,'--mode',args.mode,'--output',str(root/'acceptance')])
                if json.loads((root/'acceptance/passed.json').read_text())['status']!='passed':
                    raise RuntimeError('Acceptance did not pass')
                status('training')
                train=command+['-m','llama_pair.train',*common,'--mode',args.mode,'--output',str(root/'train')]
                if args.resume:
                    latest=(root/'train/latest.txt').read_text().strip()
                    train+=['--resume',str(root/'train'/latest)]
                run(train)
            count=json.loads((data/'manifest.json').read_text())['counts']['train']
            final=math.ceil(3*count/16)
            if not (root/'train'/f'step_{final:06d}'/'complete.json').exists():
                if args.evaluate_only:
                    raise ValueError('Evaluation-only recovery requires a complete final checkpoint')
                status('paused')
                (root/'exit_code').write_text('130\n')
                return
            checkpoints=([None] if args.mode=='full' else [])+[root/'train'/f'step_{s:06d}' for s in sorted(set([436,872,final]))]
            for checkpoint in checkpoints:
                if checkpoint is None:
                    continue
                metadata=json.loads((checkpoint/'complete.json').read_text())
                if metadata['completed_steps']!=int(checkpoint.name.split('_')[1]) or not (checkpoint/'model.pt').is_file():
                    raise ValueError(f'Incomplete checkpoint: {checkpoint}')
            for checkpoint in checkpoints:
                label='initial' if checkpoint is None else checkpoint.name
                status('evaluating',checkpoint=label)
                out=root/'evaluations'/label
                cmd=command+['-m','llama_pair.evaluate',*common,'--output',str(out)]
                if checkpoint is not None:
                    cmd+=['--checkpoint',str(checkpoint)]
                run(cmd)
                run([sys.executable,'-m','llama_pair.evaluate','--collect',str(out)])
            status('completed')
            (root/'exit_code').write_text('0\n')
        except Exception as exc:
            status('failed',error=str(exc))
            (root/'exit_code').write_text('1\n')
            raise


if __name__=='__main__':
    main()
