"""Paired Llama LR/optimizer grid, independent runs, and idle-GPU queue."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

from scripts.hd1_queue import snapshot,session_exists

CODE=Path('/data/zhangyuxuan/RavenMeZO')
BASE=Path('/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129')
STUDY=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/llama_pair_sweep_20261129')


def now():return datetime.now().astimezone().isoformat()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def code_hashes():
    folder=Path(__file__).resolve().parent
    return {name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
            for name in ['train.py','zo_optimizer.py','sweep.py','evaluate.py','model.py']}


def grid():
    conditions=[('mezo','sgd',0.,1e-6),('mezo','sgd',.9,1e-7),('mezo','adamw',0.,1e-6),('full','adamw',0.,3e-6),
                ('mezo','sgd',0.,3e-6),('mezo','sgd',.9,3e-7),('mezo','adamw',0.,3e-6),('full','adamw',0.,3e-5),
                ('mezo','sgd',.9,1e-6),('mezo','adamw',0.,1e-5)]
    jobs=[]
    for mode,opt,momentum,lr in conditions:
        for family in ['recurrent','dense']:
            label='momentum' if momentum else opt
            rate=f'{lr:.0e}'.replace('e-0','e-')
            jobs.append(dict(id=f'{family}_{mode}_{label}_lr{rate}',family=family,mode=mode,
                             optimizer=opt,momentum=momentum,lr=lr,gpu_count=2 if mode=='full' else 1))
    return jobs


def setup_plan(root,base):
    from raven_mezo.data import fingerprint
    manifest=json.loads((base/'data/gsm8k/manifest.json').read_text())
    total=math.ceil(3*manifest['counts']['train']/16)
    assert total==1306,'Unexpected dataset size; explicitly review checkpoint schedule'
    plan=dict(created_at=now(),base_storage=str(base),study_storage=str(root),jobs=grid(),
              data_sha256=fingerprint(base/'data/gsm8k'),code_hashes=code_hashes(),
              shared=dict(epochs=3,batch_size=16,epsilon=1e-3,warmup_fraction=.03,seed=42,
                          state_seed=23817,zo_seed=12345,eval_every=436,save_every=436,total_steps=total,
                          checkpoints=[436,872,total],eval_split='dev',eval_examples=512,
                          eval_state_seed=98412,max_new_tokens=1024,short_budget=256),
              reused=[dict(id=f'{f}_{m}',path=str(base/'runs'/f'{f}_{m}'),family=f,mode=m,
                           optimizer='adamw' if m=='full' else 'sgd',momentum=0.,lr=1e-5)
                      for f in ['recurrent','dense'] for m in ['full','mezo']],
              dependencies=[str(base/'runs'/f'{f}_{m}'/'evaluations/step_001306/summary.json')
                            for f in ['recurrent','dense'] for m in ['full','mezo']]+
                           [str(root.parent/'hd4_loop_geometry_exact_20261129'/f'loops_{r:02d}'/'summary.json') for r in [1,2,4,8,16]]+
                           [str(root.parent/'hd4_loop_geometry_exact_20261129'/f'loops_{r:02d}_leave21'/'summary.json') for r in [4,8,16]])
    target=root/'plan.json'
    if target.exists():raise ValueError('Plan already exists; do not overwrite an active grid')
    write_json(target,plan)
    return plan


def validate_reused(plan):
    shared=plan['shared']
    for job in plan['reused']:
        p=Path(job['path'])
        c=json.loads((p/'train/config.json').read_text())
        expected={k:job[k] for k in ['family','mode','optimizer','momentum','lr']}
        expected.update({k:shared[k] for k in ['epochs','batch_size','epsilon','warmup_fraction','seed','state_seed','zo_seed','total_steps']})
        expected['data_sha256']=plan['data_sha256']
        c.setdefault('momentum',0.)
        differences={k:(c.get(k),v) for k,v in expected.items() if c.get(k)!=v}
        if differences:raise ValueError(f'Reused baseline mismatch {job["id"]}: {differences}')
        for step in shared['checkpoints']:
            cp=p/'train'/f'step_{step:06d}'
            if json.loads((cp/'complete.json').read_text())['completed_steps']!=step or not (cp/'model.pt').exists():
                raise ValueError(f'Incomplete reused checkpoint {cp}')


def ready_gpus(gpus,counts,reserved):
    for g in gpus:
        k=g['index'];counts[k]=counts.get(k,0)+1 if g['idle'] and k not in reserved else 0
    return sorted(g['index'] for g in gpus if counts[g['index']]>=2)


def pending_dependencies(paths):
    pending=[]
    for name in paths:
        f=Path(name)
        owner=f.parent.parent.parent if f.parent.parent.name=='evaluations' else f.parent
        rc=owner/'exit_code'
        if rc.exists() and rc.read_text().strip()!='0':
            raise RuntimeError(f'Failed dependency {owner}')
        if not f.exists():pending.append(name)
    return pending


def training_command(job,plan,train_root):
    base=Path(plan['base_storage']);s=plan['shared']
    cmd=[sys.executable]
    if job['gpu_count']>1:cmd+=['-m','torch.distributed.run','--standalone','--nproc_per_node=2']
    cmd+=['-m','llama_pair.train','--family',job['family'],'--mode',job['mode'],
          '--model-dir',str(base/'models'/job['family']),'--data-dir',str(base/'data/gsm8k'),
          '--output',str(train_root),'--optimizer',job['optimizer'],'--momentum',str(job['momentum']),'--lr',str(job['lr'])]
    for key in ['epochs','batch_size','epsilon','warmup_fraction','seed','state_seed','zo_seed','eval_every','save_every']:
        cmd+=['--'+key.replace('_','-'),str(s[key])]
    return cmd


def worker(root,job_id,gpus,resume=False):
    plan=json.loads((root/'plan.json').read_text());base=Path(plan['base_storage'])
    job=next(j for j in plan['jobs'] if j['id']==job_id);s=plan['shared']
    if len(gpus.split(','))!=job['gpu_count']:raise ValueError('GPU allocation mismatch')
    if code_hashes()!=plan['code_hashes']:raise ValueError('Code changed after the validated plan')
    os.environ['CUDA_VISIBLE_DEVICES']=gpus;os.environ['HF_HUB_OFFLINE']='1'
    out=root/'runs'/job_id;out.mkdir(parents=True,exist_ok=True)
    def status(phase,**kw):write_json(out/'status.json',dict(time=now(),phase=phase,job=job,gpus=gpus,**kw))
    with (out/'run.log').open('a' if resume else 'x') as log:
        def run(command):
            log.write(json.dumps(command)+'\n');log.flush()
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        try:
            train=out/'train';final=train/f'step_{s["total_steps"]:06d}'
            if not (resume and (final/'complete.json').exists()):
                status('training');cmd=training_command(job,plan,train)
                if resume:cmd+=['--resume',str(train/(train/'latest.txt').read_text().strip())]
                run(cmd)
            for step in s['checkpoints']:
                cp=train/f'step_{step:06d}'
                if json.loads((cp/'complete.json').read_text())['completed_steps']!=step or not (cp/'model.pt').exists():
                    raise ValueError(f'Incomplete checkpoint: {cp}')
            outcomes={}
            for step in s['checkpoints']:
                label=f'step_{step:06d}';cp=train/label;ev=out/'evaluations'/label
                status('evaluating',checkpoint=label)
                cmd=[sys.executable]
                if job['gpu_count']>1:cmd+=['-m','torch.distributed.run','--standalone','--nproc_per_node=2']
                cmd+=['-m','llama_pair.evaluate','--family',job['family'],'--model-dir',str(base/'models'/job['family']),
                      '--data-dir',str(base/'data/gsm8k'),'--output',str(ev),'--checkpoint',str(cp),
                      '--split','dev','--max-new-tokens','1024','--short-budget','256','--state-seed','98412']
                run(cmd);run([sys.executable,'-m','llama_pair.evaluate','--collect',str(ev)])
                outcomes[label]=json.loads((ev/'summary.json').read_text())
            write_json(out/'summary.json',dict(job=job,evaluations=outcomes,complete=True))
            status('completed');(out/'exit_code').write_text('0\n')
        except Exception as exc:
            status('failed',error=str(exc));(out/'exit_code').write_text('1\n');raise


def queue(root,interval):
    if socket.gethostname()!='autodl-container-2ce641b020-f3493c94':raise RuntimeError('Queue is for hd-4')
    plan=json.loads((root/'plan.json').read_text())
    if code_hashes()!=plan['code_hashes']:raise ValueError('Code differs from plan')
    validate_reused(plan)
    setup=root/'setup';setup.mkdir(parents=True,exist_ok=True)
    lock=(setup/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=setup/'launches.json';launched=json.loads(path.read_text()) if path.exists() else []
    counts={}
    def event(phase,**kw):
        row=dict(time=now(),phase=phase,**kw)
        write_json(setup/'queue_status.json',row)
        with (setup/'queue_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    while True:
        if code_hashes()!=plan['code_hashes']:raise ValueError('Code changed while queue was active')
        gates=[setup/'tests_passed.json']+[setup/f'acceptance_{f}_{o}'/'passed.json' for f in ['dense','recurrent'] for o in ['momentum','adamw']]
        missing=[str(x) for x in gates if not x.exists()]
        for f in ['dense','recurrent']:
            for o in ['momentum','adamw']:
                rc=setup/f'acceptance_{f}_{o}'/'exit_code'
                if rc.exists() and rc.read_text().strip()!='0':raise RuntimeError(f'Failed acceptance: {rc.parent}')
        if missing:
            event('waiting_for_validation',missing=missing);time.sleep(interval);continue
        for gate in gates:
            if json.loads(gate.read_text())['status']!='passed':raise RuntimeError(f'Invalid gate {gate}')
        if json.loads((setup/'tests_passed.json').read_text())['code_hashes']!=plan['code_hashes']:
            raise RuntimeError('Tests did not validate planned code')
        pending=pending_dependencies(plan['dependencies'])
        if pending:
            event('waiting_for_existing_experiments',pending=pending);time.sleep(interval);continue
        for x in launched:
            rc=root/'runs'/x['id']/'exit_code'
            if rc.exists():
                x['status']='completed' if rc.read_text().strip()=='0' else 'failed'
            elif not session_exists(x['session']):x['status']='lost_session'
        write_json(path,launched)
        failures=[x for x in launched if x['status'] in ['failed','lost_session','launch_failed']]
        if failures:
            event('stopped_for_failed_job',jobs=failures);return 1
        if len(launched)==len(plan['jobs']) and all(x['status']=='completed' for x in launched):
            event('completed',jobs=launched);return 0
        reserved={g for x in launched if x['status']!='completed' for g in x['gpus']}
        gpus=snapshot();ready=ready_gpus(gpus,counts,reserved)
        event('checking_gpus',gpus=gpus,ready=ready,launched=len(launched),completed=sum(x['status']=='completed' for x in launched))
        for job in plan['jobs']:
            if any(x['id']==job['id'] for x in launched) or len(ready)<job['gpu_count']:continue
            current={x['index']:x for x in snapshot()}
            ready=[g for g in ready if current[g]['idle']]
            if len(ready)<job['gpu_count']:continue
            assigned=ready[:job['gpu_count']];session='llama-sweep-'+job['id']
            if session_exists(session):raise RuntimeError(f'Unregistered session {session}')
            cmd=[sys.executable,'-u','-m','llama_pair.sweep','worker','--study',str(root),'--job',job['id'],'--gpus',','.join(map(str,assigned))]
            entry=dict(id=job['id'],gpus=assigned,session=session,status='starting',time=now(),command=cmd)
            launched.append(entry);write_json(path,launched)
            # Sourcing the existing env avoids stale tmux-server environments.
            command='cd '+shlex.quote(str(CODE))+' && source scripts/hd1_env.sh && '+shlex.join(cmd)
            try:subprocess.run(['tmux','new-session','-d','-s',session,'bash -lc '+shlex.quote(command)],check=True)
            except Exception:
                entry['status']='launch_failed';write_json(path,launched);raise
            entry['status']='launched';write_json(path,launched);event('launched',job=entry)
            ready=ready[job['gpu_count']:];counts.update({g:0 for g in assigned})
        time.sleep(interval)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['plan','queue','worker'])
    p.add_argument('--study',type=Path,default=STUDY)
    p.add_argument('--base-storage',type=Path,default=BASE)
    p.add_argument('--interval',type=int,default=180)
    p.add_argument('--job');p.add_argument('--gpus');p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.interval<30:p.error('Polling interval must be at least 30 seconds')
    if a.action=='plan':
        plan=setup_plan(a.study,a.base_storage);validate_reused(plan)
        print(json.dumps(dict(new_jobs=len(plan['jobs']),reused=len(plan['reused'])),indent=2))
    elif a.action=='worker':
        if not a.job or not a.gpus:p.error('Worker needs job and GPUs')
        worker(a.study,a.job,a.gpus,a.resume)
    else:
        try:code=queue(a.study,a.interval) or 0
        except Exception as exc:
            write_json(a.study/'setup/queue_status.json',dict(time=now(),phase='failed',error=str(exc)))
            raise
        sys.exit(code)


if __name__=='__main__':main()
