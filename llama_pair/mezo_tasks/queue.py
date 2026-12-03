"""SST-2 then SQuAD on idle hd-4 GPUs; preflight and baselines precede each grid."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

from llama_pair.sweep import now,write_json,ready_gpus
from scripts.hd1_queue import snapshot,session_exists

CODE=Path('/data/zhangyuxuan/RavenMeZO')
BASE=Path('/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129')
STUDY=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/mezo_tasks_20261202')


def code_hashes():
    root=Path(__file__).resolve().parents[2]
    paths=list((root/'llama_pair/mezo_tasks').glob('*.py'))
    paths+=[root/p for p in ['llama_pair/tests/test_mezo_tasks.py','llama_pair/tests/test_pair.py',
                           'llama_pair/model.py','llama_pair/train.py','llama_pair/sweep.py',
                           'raven_mezo/model.py','raven_mezo/data.py','raven_mezo/estimators.py',
                           'scripts/hd1_queue.py','vendor/raven/raven_modeling_minimal.py']]
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def grid():
    jobs=[dict(id='distributed_acceptance',kind='tiny',stage=0,gpu_count=2)]
    for task,stage in [('sst2',1),('squad',3)]:
        for family in ['dense','recurrent']:
            jobs.append(dict(id=f'{task}_{family}_baseline',kind='baseline',task=task,family=family,stage=stage,gpu_count=2))
        conditions=[('mezo',1e-7),('mezo',1e-6),('full',1e-6),('full',3e-6),('full',1e-5),('full',5e-5),('full',8e-5)]
        if task=='squad':conditions.insert(2,('mezo',5e-7))
        for mode,lr in conditions:
            for family in ['dense','recurrent']:
                jobs.append(dict(id=f'{task}_{family}_{mode}_{lr:g}',kind='train',task=task,family=family,
                                 mode=mode,lr=lr,stage=stage+1,gpu_count=2 if mode=='full' else 1))
    return jobs


def setup(root):
    from raven_mezo.data import fingerprint
    from .core import VERSION,UPSTREAM
    if (root/'plan.json').exists():raise ValueError('Plan already exists')
    datasets={}
    for task in ['sst2','squad']:
        data=root/'data'/task;manifest=json.loads((data/'manifest.json').read_text())
        if manifest['version']!=VERSION or manifest['stats']['train']['examples']!=1000 or manifest['stats']['dev']['examples']!=500:
            raise ValueError('Prepared data protocol mismatch')
        datasets[task]=dict(path=str(data),sha256=fingerprint(data),version=VERSION,manifest=manifest)
    plan=dict(created_at=now(),study_storage=str(root),base_storage=str(BASE),datasets=datasets,
              jobs=grid(),code_hashes=code_hashes(),upstream_commit=UPSTREAM,
              model_policy='existing paired math-posttrained Llama; recurrent fixed four loops',
              precision='FP32 and TF32 off, matching previous pair studies; not upstream OPT FP16',
              sampling='official numpy RandomState(0) split; deterministic epoch shuffles with seed 42',
              selection='per-run checkpoint by dev CE; compare LR by dev task metric; test never selects',
              queue_policy='180 seconds, two idle observations, no compute PID, <=256 MiB, <=5% utilization',
              retention='best and latest complete checkpoints per run')
    write_json(root/'plan.json',plan);return plan


def command(module,gpus=1):
    args=[sys.executable]
    if gpus>1:args+=['-m','torch.distributed.run','--standalone',f'--nproc_per_node={gpus}']
    return args+['-m',module]


def resume_ready(job):
    if not job.get('resume'):return True
    report=Path(job['resume_validation'])
    if not report.exists():return False
    result=json.loads(report.read_text())
    if result['status']!='passed' or result['step']!=job['resume_step']:
        raise ValueError('Checkpoint validation failed or wrong step')
    if Path(result['checkpoint']).resolve()!=Path(job['resume_checkpoint']).resolve():
        raise ValueError('Validated checkpoint differs from the requested resume')
    return True


def worker(root,job_id,gpus,resume=False):
    plan=json.loads((root/'plan.json').read_text());job=next(x for x in plan['jobs'] if x['id']==job_id)
    if code_hashes()!=plan['code_hashes'] or len(gpus.split(','))!=job['gpu_count']:raise ValueError('Worker code/allocation mismatch')
    os.environ['CUDA_VISIBLE_DEVICES']=gpus;os.environ['HF_HUB_OFFLINE']='1'
    out=root/'runs'/job_id;out.mkdir(parents=True,exist_ok=True)
    if job.get('resume') and not resume:raise ValueError('This job requires explicit resume')
    if resume and job.get('resume') and not resume_ready(job):raise ValueError('Checkpoint not yet verified')
    if resume and (out/'exit_code').exists():
        if (out/'exit_code').read_text().strip()=='0':raise ValueError('Already completed')
        (out/'exit_code').unlink()
    def status(phase,**kw):write_json(out/'status.json',dict(time=now(),phase=phase,job=job,gpus=gpus,**kw))
    with (out/'run.log').open('a' if resume else 'x') as log:
        def run(cmd,env=None):
            log.write(json.dumps(cmd)+'\n');log.flush()
            subprocess.run(cmd,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        try:
            if job['kind']=='tiny':
                status('validation')
                run(command('llama_pair.mezo_tasks.acceptance',2)+['--tiny','--output',str(out/'passed.json')])
            else:
                data=plan['datasets'][job['task']]['path'];model=str(BASE/'models'/job['family'])
                common=['--task',job['task'],'--family',job['family'],'--model-dir',model,'--data-dir',data]
                cp=None
                if job['kind']=='baseline':
                    for mode in ['full','mezo']:
                        status('validation',mode=mode)
                        env=dict(os.environ)
                        if mode=='mezo':env['CUDA_VISIBLE_DEVICES']=gpus.split(',')[0]
                        run(command('llama_pair.mezo_tasks.acceptance',2 if mode=='full' else 1)+common+
                            ['--mode',mode,'--output',str(out/f'acceptance_{mode}.json')],env)
                else:
                    from .train import config_for
                    cfg=config_for(plan,job,job['gpu_count']);train=out/'train'
                    if not (resume and (train/f'step_{cfg["total_steps"]:06d}/complete.json').exists()):
                        status('training')
                        cmd=command('llama_pair.mezo_tasks.train',job['gpu_count'])+['--study',str(root),'--job',job_id,'--output',str(train)]
                        if resume:
                            latest=train/(train/'latest.txt').read_text().strip()
                            if job.get('resume') and latest.resolve()!=Path(job['resume_checkpoint']).resolve():
                                raise ValueError('Latest checkpoint changed after validation')
                            cmd+=['--resume',str(latest)]
                        run(cmd)
                    selection=json.loads((train/'selection.json').read_text())
                    if selection['latest_step']!=cfg['total_steps']:raise RuntimeError('Training paused before completion')
                    cp=train/f'step_{selection["best_step"]:06d}'
                status('evaluating',checkpoint=str(cp) if cp else 'released_original')
                ev=out/'evaluations'
                cmd=command('llama_pair.mezo_tasks.evaluate',job['gpu_count'])+common+['--output',str(ev),'--split','both']
                if cp:cmd+=['--checkpoint',str(cp)]
                run(cmd)
                outcomes={}
                for split in ['dev','test']:
                    run(command('llama_pair.mezo_tasks.evaluate')+['--collect',str(ev/split)])
                    outcomes[split]=json.loads((ev/split/'summary.json').read_text())
                write_json(out/'summary.json',dict(job=job,evaluations=outcomes,checkpoint=str(cp) if cp else None,complete=True))
            status('completed');(out/'exit_code').write_text('0\n')
        except Exception as exc:
            status('failed',error=str(exc));(out/'exit_code').write_text('1\n');raise


def pending_stage(jobs,launched):
    completed={x['id'] for x in launched if x['status']=='completed'}
    pending=[j for j in jobs if j['id'] not in completed]
    return min(j['stage'] for j in pending) if pending else None


def queue(root,interval=180):
    if interval<180:raise ValueError('Two idle observations must be at least 180 seconds apart')
    if socket.gethostname()!='autodl-container-2ce641b020-f3493c94':raise RuntimeError('Queue targets hd-4')
    plan=json.loads((root/'plan.json').read_text());setup_dir=root/'setup';setup_dir.mkdir(parents=True,exist_ok=True)
    lock=(setup_dir/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    launches=setup_dir/'launches.json';launched=json.loads(launches.read_text()) if launches.exists() else [];counts={}
    def event(phase,**kw):
        row=dict(time=now(),phase=phase,**kw);write_json(setup_dir/'queue_status.json',row)
        with (setup_dir/'queue_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    while True:
        if code_hashes()!=plan['code_hashes']:raise RuntimeError('Fixed source changed')
        check=json.loads((setup_dir/'cpu_tests.json').read_text())
        if check['status']!='passed' or check['code_hashes']!=plan['code_hashes']:raise RuntimeError('CPU acceptance missing/stale')
        for item in launched:
            rc=root/'runs'/item['id']/'exit_code'
            if rc.exists():item['status']='completed' if rc.read_text().strip()=='0' else 'failed'
            elif not session_exists(item['session']):item['status']='lost_session'
        write_json(launches,launched)
        failed=[x for x in launched if x['status'] in ['failed','lost_session','launch_failed']]
        if failed:raise RuntimeError('Failed workers: '+str([x['id'] for x in failed]))
        stage=pending_stage(plan['jobs'],launched)
        if stage is None:event('completed');return
        reserved={g for x in launched if x['status']!='completed' for g in x['gpus']}
        gpus=snapshot();ready=ready_gpus(gpus,counts,reserved)
        event('checking_gpus',stage=stage,gpus=gpus,ready=ready,launched=len(launched),
              completed=sum(x['status']=='completed' for x in launched))
        for job in plan['jobs']:
            if job['stage']!=stage or any(x['id']==job['id'] for x in launched) or len(ready)<job['gpu_count']:continue
            if not resume_ready(job):
                event('waiting_for_checkpoint_validation',job=job['id']);continue
            current={x['index']:x for x in snapshot()};ready=[g for g in ready if current[g]['idle']]
            if len(ready)<job['gpu_count']:continue
            assigned=ready[:job['gpu_count']];session='mezo-tasks-'+job['id']
            if session_exists(session):raise RuntimeError('Unregistered session '+session)
            cmd=command('llama_pair.mezo_tasks.queue')+['worker','--study',str(root),'--job',job['id'],'--gpus',','.join(map(str,assigned))]
            if job.get('resume'):cmd+=['--resume']
            item=dict(id=job['id'],gpus=assigned,session=session,status='starting',time=now(),command=cmd)
            launched.append(item);write_json(launches,launched)
            shell='cd '+shlex.quote(str(CODE))+' && source scripts/hd1_env.sh && '+shlex.join(cmd)
            try:subprocess.run(['tmux','new-session','-d','-s',session,'bash -lc '+shlex.quote(shell)],check=True)
            except Exception:item['status']='launch_failed';write_json(launches,launched);raise
            item['status']='launched';write_json(launches,launched)
            event('launched',job=job['id'],gpus=assigned)
            ready=ready[job['gpu_count']:];counts.update({g:0 for g in assigned})
        time.sleep(interval)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['setup','queue','worker'])
    p.add_argument('--study',type=Path,default=STUDY);p.add_argument('--job');p.add_argument('--gpus')
    p.add_argument('--resume',action='store_true');p.add_argument('--interval',type=int,default=180);a=p.parse_args()
    if a.action=='setup':print(json.dumps(setup(a.study),indent=2))
    elif a.action=='worker':worker(a.study,a.job,a.gpus,a.resume)
    else:
        try:queue(a.study,a.interval)
        except Exception as exc:write_json(a.study/'setup/queue_status.json',dict(time=now(),phase='failed',error=str(exc)));raise


if __name__=='__main__':main()
