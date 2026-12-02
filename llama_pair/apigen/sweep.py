"""APIGen paired FO-Adam / MeZO-SGD sweep using the existing idle-GPU policy."""
import argparse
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
from llama_pair.sweep import now,write_json,ready_gpus

CODE=Path('/data/zhangyuxuan/RavenMeZO')
BASE=Path('/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129')
DATA=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_20261130/data')
STUDY=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_sweep_20261201')


def code_hashes():
    root=Path(__file__).resolve().parents[2]
    names=['llama_pair/train.py','llama_pair/model.py','llama_pair/acceptance.py',
           'llama_pair/zo_optimizer.py','llama_pair/apigen/sweep.py','llama_pair/apigen/evaluate.py',
           'llama_pair/apigen/core.py','llama_pair/apigen/audit.py',
           'raven_mezo/data.py','raven_mezo/estimators.py','raven_mezo/model.py','raven_mezo/train.py',
           'llama_pair/sweep.py','scripts/hd1_queue.py']
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def grid():
    conditions=[('full',3e-6),('mezo',1e-6),('full',1e-5),('mezo',3e-6),
                ('full',1e-6),('mezo',3e-7),('full',3e-5),('mezo',1e-5)]
    return [dict(id=f'{family}_{mode}_{"adam" if mode=="full" else "sgd"}_lr{lr:.0e}',
                 family=family,mode=mode,optimizer='adam' if mode=='full' else 'sgd',
                 lr=lr,momentum=0.,gpu_count=2 if mode=='full' else 1,
                 activation_checkpointing=mode=='full')
            for mode,lr in conditions for family in ('recurrent','dense')]


def setup_plan(root,base,data,epochs=1.):
    from raven_mezo.data import fingerprint
    manifest=json.loads((data/'manifest.json').read_text())
    if manifest['dataset']!='Salesforce/xlam-function-calling-60k':
        raise ValueError('Expected the prepared original APIGen data')
    count=manifest['stats']['train']['kept']
    total=math.ceil(epochs*count/16)
    save_every=math.ceil(total/2)
    checkpoints=sorted(set(range(save_every,total,save_every))|{total})
    if total<2:raise ValueError('Training budget too small')
    plan=dict(created_at=now(),base_storage=str(base),data_storage=str(data),study_storage=str(root),
              jobs=grid(),data_sha256=fingerprint(data),code_hashes=code_hashes(),
              shared=dict(epochs=epochs,batch_size=16,epsilon=1e-3,warmup_fraction=.03,seed=42,
                          state_seed=23817,zo_seed=12345,eval_every=save_every,save_every=save_every,
                          total_steps=total,checkpoints=checkpoints,train_examples=count,
                          eval_examples=manifest['stats']['dev']['kept'],eval_state_seed=98412,
                          max_new_tokens=512,weight_decay=0,clip=0,precision='fp32_tf32_off',
                          selection='dev complete call exact; also report recovered exact and format compliance'),
              starts_from='released snapshots for every run; no GSM8K or cross-LR warm start')
    if (root/'plan.json').exists():raise ValueError('Plan already exists; do not overwrite')
    write_json(root/'plan.json',plan)
    return plan


def training_command(job,plan,train):
    s=plan['shared'];base=Path(plan['base_storage'])
    cmd=[sys.executable]
    if job['gpu_count']>1:cmd+=['-m','torch.distributed.run','--standalone',f'--nproc_per_node={job["gpu_count"]}']
    cmd+=['-m','llama_pair.train','--family',job['family'],'--mode',job['mode'],
          '--optimizer',job['optimizer'],'--lr',str(job['lr']),'--momentum','0',
          '--model-dir',str(base/'models'/job['family']),'--data-dir',plan['data_storage'],'--output',str(train)]
    for key in ('epochs','batch_size','epsilon','warmup_fraction','seed','state_seed','zo_seed','eval_every','save_every'):
        cmd+=['--'+key.replace('_','-'),str(s[key])]
    if job['activation_checkpointing']:cmd+=['--activation-checkpointing']
    return cmd


def worker(root,job_id,gpus,resume=False):
    plan=json.loads((root/'plan.json').read_text());s=plan['shared']
    job=next(j for j in plan['jobs'] if j['id']==job_id)
    if len(gpus.split(','))!=job['gpu_count'] or code_hashes()!=plan['code_hashes']:
        raise ValueError('Allocation or planned code mismatch')
    os.environ['CUDA_VISIBLE_DEVICES']=gpus;os.environ['HF_HUB_OFFLINE']='1'
    out=root/'runs'/job_id;out.mkdir(parents=True,exist_ok=True)
    def status(phase,**kw):write_json(out/'status.json',dict(time=now(),phase=phase,job=job,gpus=gpus,**kw))
    with (out/'run.log').open('a' if resume else 'x') as log:
        def run(cmd):
            log.write(json.dumps(cmd)+'\n');log.flush()
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        try:
            train=out/'train';final=train/f'step_{s["total_steps"]:06d}'
            if not (resume and (final/'complete.json').exists()):
                status('training');cmd=training_command(job,plan,train)
                if resume:cmd+=['--resume',str(train/(train/'latest.txt').read_text().strip())]
                run(cmd)
            outcomes={}
            for step in s['checkpoints']:
                label=f'step_{step:06d}';cp=train/label;ev=out/'evaluations'/label
                if json.loads((cp/'complete.json').read_text())['completed_steps']!=step:
                    raise ValueError(f'Incomplete checkpoint: {cp}')
                status('evaluating',checkpoint=label)
                cmd=[sys.executable]
                if job['gpu_count']>1:cmd+=['-m','torch.distributed.run','--standalone',f'--nproc_per_node={job["gpu_count"]}']
                cmd+=['-m','llama_pair.apigen.evaluate','--family',job['family'],
                      '--model-dir',str(Path(plan['base_storage'])/'models'/job['family']),
                      '--data-dir',plan['data_storage'],'--output',str(ev),'--checkpoint',str(cp),
                      '--max-new-tokens',str(s['max_new_tokens']),'--state-seed',str(s['eval_state_seed'])]
                run(cmd)
                run([sys.executable,'-m','llama_pair.apigen.evaluate','--collect',str(ev)])
                run([sys.executable,'-m','llama_pair.apigen.audit','--output',str(ev)])
                outcomes[label]=json.loads((ev/'summary.json').read_text())
            write_json(out/'summary.json',dict(job=job,evaluations=outcomes,complete=True))
            status('completed');(out/'exit_code').write_text('0\n')
        except Exception as exc:
            status('failed',error=str(exc));(out/'exit_code').write_text('1\n');raise


def validation_ready(root,plan):
    names=['cpu_tests','tiny_adam_checkpoint']+[f'acceptance_{f}_{m}' for f in ('dense','recurrent') for m in ('full','mezo')]
    pending=[]
    for name in names:
        p=root/'setup'/name
        rc=p/'exit_code'
        if rc.exists() and rc.read_text().strip()!='0':raise RuntimeError(f'Failed validation {name}')
        if not (p/'passed.json').exists() or not rc.exists():pending.append(name);continue
        meta=json.loads((p/'passed.json').read_text())
        if meta['status']!='passed' or meta['code_hashes']!=plan['code_hashes']:
            raise RuntimeError(f'Validation code mismatch: {name}')
    return pending


def queue(root,interval):
    if socket.gethostname()!='autodl-container-2ce641b020-f3493c94':raise RuntimeError('Queue is for hd-4')
    plan=json.loads((root/'plan.json').read_text());setup=root/'setup';setup.mkdir(parents=True,exist_ok=True)
    lock=(setup/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=setup/'launches.json';launched=json.loads(path.read_text()) if path.exists() else [];counts={}
    def event(phase,**kw):
        row=dict(time=now(),phase=phase,**kw);write_json(setup/'queue_status.json',row)
        with (setup/'queue_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    while True:
        if code_hashes()!=plan['code_hashes']:raise RuntimeError('Code changed while queue active')
        missing=validation_ready(root,plan)
        if missing:event('waiting_for_validation',missing=missing);time.sleep(interval);continue
        for item in launched:
            rc=root/'runs'/item['id']/'exit_code'
            if rc.exists():item['status']='completed' if rc.read_text().strip()=='0' else 'failed'
            elif not session_exists(item['session']):item['status']='lost_session'
        write_json(path,launched)
        failed=[x for x in launched if x['status'] in ('failed','lost_session','launch_failed')]
        if failed:event('stopped_for_failed_job',jobs=failed);return 1
        if len(launched)==len(plan['jobs']) and all(x['status']=='completed' for x in launched):
            event('completed',jobs=launched);return 0
        reserved={g for x in launched if x['status']!='completed' for g in x['gpus']}
        gpus=snapshot();ready=ready_gpus(gpus,counts,reserved)
        event('checking_gpus',gpus=gpus,ready=ready,launched=len(launched),completed=sum(x['status']=='completed' for x in launched))
        for job in plan['jobs']:
            if any(x['id']==job['id'] for x in launched) or len(ready)<job['gpu_count']:continue
            current={x['index']:x for x in snapshot()};ready=[g for g in ready if current[g]['idle']]
            if len(ready)<job['gpu_count']:continue
            assigned=ready[:job['gpu_count']];session='apigen-'+job['id']
            if session_exists(session):raise RuntimeError(f'Unregistered session {session}')
            cmd=[sys.executable,'-u','-m','llama_pair.apigen.sweep','worker','--study',str(root),'--job',job['id'],'--gpus',','.join(map(str,assigned))]
            entry=dict(id=job['id'],gpus=assigned,session=session,status='starting',time=now(),command=cmd)
            launched.append(entry);write_json(path,launched)
            command='cd '+shlex.quote(str(CODE))+' && source scripts/hd1_env.sh && '+shlex.join(cmd)
            try:subprocess.run(['tmux','new-session','-d','-s',session,'bash -lc '+shlex.quote(command)],check=True)
            except Exception:entry['status']='launch_failed';write_json(path,launched);raise
            entry['status']='launched';write_json(path,launched);event('launched',job=entry)
            ready=ready[job['gpu_count']:];counts.update({g:0 for g in assigned})
        time.sleep(interval)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('plan','queue','worker'))
    p.add_argument('--study',type=Path,default=STUDY);p.add_argument('--base-storage',type=Path,default=BASE)
    p.add_argument('--data',type=Path,default=DATA);p.add_argument('--epochs',type=float,default=1.)
    p.add_argument('--interval',type=int,default=180);p.add_argument('--job');p.add_argument('--gpus');p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.interval<30 or a.epochs<=0:p.error('Invalid polling interval or epoch budget')
    if a.action=='plan':
        plan=setup_plan(a.study,a.base_storage,a.data,a.epochs)
        print(json.dumps({'jobs':len(plan['jobs']),'shared':plan['shared']},indent=2))
    elif a.action=='worker':
        if not a.job or not a.gpus:p.error('Worker requires job and GPUs')
        worker(a.study,a.job,a.gpus,a.resume)
    else:
        try:code=queue(a.study,a.interval) or 0
        except Exception as exc:
            write_json(a.study/'setup/queue_status.json',dict(time=now(),phase='failed',error=str(exc)));raise
        sys.exit(code)


if __name__=='__main__':main()
