"""Queue paired APIGen checkpoint geometry after training queues finish dispatch."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import socket
import subprocess
import sys
import time

from . import sweep,long_run
from llama_pair.sweep import now,write_json,ready_gpus
from scripts.hd1_queue import snapshot,session_exists
from raven_mezo.data import fingerprint,load_rows

CODE=sweep.CODE
STUDY=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_geometry_20261201')


def code_hashes():
    result=long_run.code_hashes();root=Path(__file__).resolve().parents[2]
    for name in ['llama_pair/loop_geometry.py','llama_pair/loop_geometry_exact.py',
                 'llama_pair/apigen/geometry.py','llama_pair/apigen/geometry_queue.py',
                 'llama_pair/tests/test_apigen_geometry.py']:
        result[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    return result


def sample_rows(data):
    result={}
    for split,seed in [('train',20261201),('dev',20261202)]:
        rows=load_rows(Path(data)/f'{split}.jsonl');indices=random.Random(seed).sample(range(len(rows)),32)
        selected=[rows[i] for i in indices]
        result[split]=dict(seed=seed,indices=indices,ids=[r['id'] for r in selected],
                           lengths=[len(r['ids']) for r in selected],
                           target_tokens=[sum(x!=-100 for x in r['labels']) for r in selected])
    return result


def setup(root):
    old=json.loads((sweep.STUDY/'plan.json').read_text())
    long=json.loads((long_run.STUDY/'plan.json').read_text())
    if sweep.code_hashes()!=old['code_hashes'] or long_run.code_hashes()!=long['code_hashes']:
        raise ValueError('Training queue source differs from its fixed plan')
    if (root/'plan.json').exists():raise ValueError('Geometry plan already exists')
    if fingerprint(old['data_storage'])!=old['data_sha256']:raise ValueError('Dataset changed')
    jobs=[]
    for stage in ['original','fo_3638','mezo_3638','mezo_long_20000']:
        for family in ['recurrent','dense']:
            cp=None;steps=0
            if stage in ['fo_3638','mezo_3638']:
                arm='full_adam' if stage=='fo_3638' else 'mezo_sgd';steps=3638
                cp=sweep.STUDY/'runs'/f'{family}_{arm}_lr3e-06'/'train/step_003638'
            elif stage=='mezo_long_20000':
                steps=20000
                arm=next(j for j in long['jobs'] if j['family']==family)
                cp=long_run.STUDY/'runs'/arm['id']/'train/step_020000'
            jobs.append(dict(id=f'{family}_{stage}',family=family,stage=stage,
                             checkpoint=str(cp) if cp else None,completed_steps=steps,gpu_count=1))
    plan=dict(created_at=now(),study_storage=str(root),base_storage=old['base_storage'],
              data_storage=old['data_storage'],data_sha256=old['data_sha256'],
              sample=sample_rows(old['data_storage']),jobs=jobs,code_hashes=code_hashes(),
              predecessors=[dict(study=str(sweep.STUDY),session='apigen-sweep-queue'),
                            dict(study=str(long_run.STUDY),session='apigen-mezo-long-queue')],
              settings=dict(power_iterations=128,min_trace_probes=64,max_trace_probes=256,
                            step_directions=16,step_epsilons=[1e-3,1e-4],
                            fo_step_lrs=[1e-6,1e-5,1e-4,1e-3,1e-2],
                            zo_step_lrs=[1e-7,3e-7,1e-6,3e-6,1e-5],
                            gradient_radii=[1e-3,3e-3,1e-2,3e-2],max_concurrent=2),
              matrix='all-parameter pointwise GGN',selection='fixed LR 3e-6 and step 3638 for matched old FO/MeZO; no per-model best-checkpoint selection')
    write_json(root/'plan.json',plan);return plan


def predecessors_state(entries):
    pending=[];reserved=set()
    for entry in entries:
        root=Path(entry['study']);plan=json.loads((root/'plan.json').read_text())
        path=root/'setup/launches.json';launched=json.loads(path.read_text()) if path.exists() else []
        missing={j['id'] for j in plan['jobs']}-{j['id'] for j in launched}
        if missing and not session_exists(entry['session']):raise RuntimeError(f'Missing training queue {entry["session"]}')
        pending.extend(sorted(missing))
        for item in launched:
            rc=root/'runs'/item['id']/'exit_code'
            if rc.exists():
                if rc.read_text().strip()!='0':raise RuntimeError(f'Training failed: {item["id"]}')
            elif not session_exists(item['session']):raise RuntimeError(f'Lost training worker: {item["id"]}')
            else:reserved.update(item['gpus'])
    return pending,reserved


def checkpoint_ready(job):
    if not job['checkpoint']:return True
    cp=Path(job['checkpoint']);marker=cp/'complete.json'
    if not marker.exists():return False
    if json.loads(marker.read_text())['completed_steps']!=job['completed_steps']:
        raise ValueError(f'Checkpoint marker has wrong step: {cp}')
    if not (cp/'model.pt').exists():raise ValueError(f'Complete marker without model: {cp}')
    return True


def worker(root,job_id,gpu):
    plan=json.loads((root/'plan.json').read_text());job=next(j for j in plan['jobs'] if j['id']==job_id)
    if code_hashes()!=plan['code_hashes'] or not checkpoint_ready(job):raise ValueError('Code/checkpoint not ready')
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu);os.environ['HF_HUB_OFFLINE']='1'
    out=root/'runs'/job_id;out.mkdir(parents=True,exist_ok=True)
    def status(phase,**kw):write_json(out/'status.json',dict(time=now(),phase=phase,job=job,gpu=gpu,**kw))
    command=[sys.executable,'-u','-m','llama_pair.apigen.geometry','--study',str(root),'--job',job_id]
    try:
        with (out/'run.log').open('x') as log:
            acceptance=root/'setup'/f'acceptance_{job["family"]}.json'
            if not acceptance.exists():
                status('preflight')
                test=root/'preflight'/job['family']
                subprocess.run(command+['--output',str(test),'--preflight'],stdout=log,stderr=subprocess.STDOUT,check=True)
                summary=json.loads((test/'summary.json').read_text())
                if summary['status']!='passed':raise RuntimeError('Real-model preflight failed')
                write_json(acceptance,dict(status='passed',code_hashes=plan['code_hashes'],summary=summary))
            elif json.loads(acceptance.read_text())['code_hashes']!=plan['code_hashes']:
                raise ValueError('Stale real-model preflight')
            status('measuring')
            subprocess.run(command+['--output',str(out/'measurement')],stdout=log,stderr=subprocess.STDOUT,check=True)
            result=json.loads((out/'measurement/summary.json').read_text())
            status('completed',spectral_checks_passed=result['spectral_checks_passed'])
            (out/'exit_code').write_text('0\n')
    except Exception as exc:
        status('failed',error=str(exc));(out/'exit_code').write_text('1\n');raise


def queue(root,interval=180):
    if interval<180:raise ValueError('Require two idle observations 180s apart')
    if socket.gethostname()!='autodl-container-2ce641b020-f3493c94':raise RuntimeError('This queue targets hd-4')
    plan=json.loads((root/'plan.json').read_text());setup_dir=root/'setup';setup_dir.mkdir(parents=True,exist_ok=True)
    lock=(setup_dir/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=setup_dir/'launches.json';launched=json.loads(path.read_text()) if path.exists() else [];counts={}
    def event(phase,**kw):
        row=dict(time=now(),phase=phase,**kw);write_json(setup_dir/'queue_status.json',row)
        with (setup_dir/'queue_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    while True:
        if code_hashes()!=plan['code_hashes']:raise ValueError('Geometry code changed')
        passed=json.loads((setup_dir/'passed.json').read_text())
        if passed['status']!='passed' or passed['code_hashes']!=plan['code_hashes']:raise ValueError('Stale validation')
        pending,foreign=predecessors_state(plan['predecessors'])
        for item in launched:
            rc=root/'runs'/item['id']/'exit_code'
            if rc.exists():item['status']='completed' if rc.read_text().strip()=='0' else 'failed'
            elif not session_exists(item['session']):item['status']='lost_session'
        write_json(path,launched)
        failed=[x['id'] for x in launched if x['status'] in ['failed','lost_session','launch_failed']]
        if failed:raise RuntimeError(f'Diagnostic jobs failed: {failed}')
        active=[x for x in launched if x['status']!='completed']
        if len(launched)==len(plan['jobs']) and not active:event('completed');return
        if pending:
            counts.clear();event('waiting_for_training_dispatch',pending=pending);time.sleep(interval);continue
        reserved=foreign|{g for item in active for g in item['gpus']}
        gpus=snapshot();ready=ready_gpus(gpus,counts,reserved)
        waiting=[j['id'] for j in plan['jobs'] if not checkpoint_ready(j)]
        event('checking_gpus',ready=ready,gpus=gpus,waiting_for_checkpoints=waiting,active=len(active))
        slots=plan['settings']['max_concurrent']-len(active)
        for job in plan['jobs']:
            if slots<=0 or not ready:break
            if any(x['id']==job['id'] for x in launched) or not checkpoint_ready(job):continue
            current={x['index']:x for x in snapshot()};ready=[g for g in ready if current[g]['idle']]
            if not ready:break
            gpu=ready.pop(0);session='apigen-geo-'+job['id']
            if session_exists(session):raise RuntimeError('Existing unregistered geometry session')
            command=[sys.executable,'-u','-m','llama_pair.apigen.geometry_queue','worker',
                     '--study',str(root),'--job',job['id'],'--gpu',str(gpu)]
            item=dict(id=job['id'],gpus=[gpu],session=session,status='starting',time=now(),command=command)
            launched.append(item);write_json(path,launched)
            launch='cd '+shlex.quote(str(CODE))+' && source scripts/hd1_env.sh && '+shlex.join(command)
            try:subprocess.run(['tmux','new-session','-d','-s',session,launch],check=True)
            except Exception:item['status']='launch_failed';write_json(path,launched);raise
            item['status']='launched';write_json(path,launched);slots-=1;counts[gpu]=0
            event('launched',job=job['id'],gpu=gpu)
        time.sleep(interval)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['setup','queue','worker'])
    p.add_argument('--study',type=Path,default=STUDY);p.add_argument('--job');p.add_argument('--gpu')
    p.add_argument('--interval',type=int,default=180);a=p.parse_args()
    if a.action=='setup':print(json.dumps(setup(a.study),indent=2))
    elif a.action=='worker':worker(a.study,a.job,a.gpu)
    else:
        try:queue(a.study,a.interval)
        except Exception as exc:
            write_json(a.study/'setup/queue_status.json',dict(time=now(),phase='failed',error=str(exc)));raise


if __name__=='__main__':main()
