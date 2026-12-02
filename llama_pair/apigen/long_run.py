"""Two APIGen long-budget runs, waiting behind already-authorized sweep launches."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

from . import sweep
from llama_pair.sweep import now,write_json,ready_gpus
from scripts.hd1_queue import snapshot,session_exists

CODE=sweep.CODE
STUDY=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/apigen_mezo_long_20261201')
UPSTREAM=sweep.STUDY
BASE_HASHES=sweep.code_hashes


def code_hashes():
    result=BASE_HASHES();root=Path(__file__).resolve().parents[2]
    for name in ['llama_pair/apigen/long_run.py','llama_pair/apigen/long_train.py','llama_pair/tests/test_apigen_long.py']:
        result[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    return result


def setup(root):
    old=json.loads((UPSTREAM/'plan.json').read_text())
    if BASE_HASHES()!=old['code_hashes']:raise ValueError('Original sweep source changed')
    if (root/'plan.json').exists():raise ValueError('Plan already exists')
    s=dict(old['shared'])
    s.update(total_steps=20000,epochs=20000*16/s['train_examples'],epsilon=1e-4,warmup_fraction=0.,
             lr_schedule='constant',eval_every=1000,save_every=None,
             checkpoints=[3638,8000,12000,16000,20000],
             selection='LR 3e-6 selected by completed validation CE; generation exact remains a separate outcome')
    plan=dict(created_at=now(),base_storage=old['base_storage'],data_storage=old['data_storage'],
              study_storage=str(root),data_sha256=old['data_sha256'],code_hashes=code_hashes(),
              shared=s,predecessor=str(UPSTREAM),starts_from='released originals; no warm start',
              jobs=[dict(id=f'{family}_mezo_sgd_lr3e-06_eps1e-04_20k',family=family,mode='mezo',
                         optimizer='sgd',lr=3e-6,momentum=0.,gpu_count=1,activation_checkpointing=False)
                    for family in ('recurrent','dense')])
    write_json(root/'plan.json',plan);return plan


def training_command(job,plan,train):
    return [sys.executable,'-u','-m','llama_pair.apigen.long_train','--study',plan['study_storage'],
            '--job',job['id'],'--output',str(train)]


def upstream_state(root):
    """No competing dispatch: new jobs wait until every old job has been assigned."""
    root=Path(root);plan=json.loads((root/'plan.json').read_text())
    path=root/'setup/launches.json';launched=json.loads(path.read_text()) if path.exists() else []
    reserved=set()
    for item in launched:
        rc=root/'runs'/item['id']/'exit_code'
        if rc.exists():
            if rc.read_text().strip()!='0':raise RuntimeError(f'Predecessor failed: {item["id"]}')
        elif not session_exists(item['session']):raise RuntimeError(f'Lost predecessor worker: {item["id"]}')
        else:reserved.update(item['gpus'])
    pending={j['id'] for j in plan['jobs']}-{j['id'] for j in launched}
    if pending and not session_exists('apigen-sweep-queue'):
        raise RuntimeError('Predecessor still has pending jobs but its queue is not running')
    return sorted(pending),reserved


def queue(root,interval=180):
    if interval<180:raise ValueError('Idle observations must be at least 180 seconds apart')
    if socket.gethostname()!='autodl-container-2ce641b020-f3493c94':raise RuntimeError('This queue targets hd-4')
    plan=json.loads((root/'plan.json').read_text());directory=root/'setup';directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=directory/'launches.json';launched=json.loads(path.read_text()) if path.exists() else [];counts={}
    def event(phase,**kwargs):
        row=dict(time=now(),phase=phase,**kwargs);write_json(directory/'queue_status.json',row)
        with (directory/'queue_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    while True:
        if code_hashes()!=plan['code_hashes']:raise RuntimeError('Long-run code changed')
        validation=json.loads((directory/'passed.json').read_text())
        if validation['status']!='passed' or validation['code_hashes']!=plan['code_hashes']:
            raise RuntimeError('Validation does not match code')
        pending,foreign=upstream_state(plan['predecessor'])
        for item in launched:
            rc=root/'runs'/item['id']/'exit_code'
            if rc.exists():item['status']='completed' if rc.read_text().strip()=='0' else 'failed'
            elif not session_exists(item['session']):item['status']='lost_session'
        write_json(path,launched)
        failed=[x['id'] for x in launched if x['status'] in ('failed','lost_session','launch_failed')]
        if failed:raise RuntimeError(f'Long job failed: {failed}')
        if len(launched)==len(plan['jobs']) and all(x['status']=='completed' for x in launched):
            event('completed');return
        if pending:
            counts.clear();event('waiting_for_predecessor_dispatch',pending=pending)
            time.sleep(interval);continue
        reserved=foreign|{g for x in launched if x['status']!='completed' for g in x['gpus']}
        gpus=snapshot();ready=ready_gpus(gpus,counts,reserved)
        event('checking_gpus',gpus=gpus,ready=ready,launched=len(launched),reserved=sorted(reserved))
        for job in plan['jobs']:
            if any(x['id']==job['id'] for x in launched) or not ready:continue
            current={x['index']:x for x in snapshot()};ready=[g for g in ready if current[g]['idle']]
            if not ready:continue
            gpu=ready.pop(0);session='apigen-long-'+job['family']
            if session_exists(session):raise RuntimeError(f'Unregistered session: {session}')
            cmd=[sys.executable,'-u','-m','llama_pair.apigen.long_run','worker','--study',str(root),
                 '--job',job['id'],'--gpus',str(gpu)]
            entry=dict(id=job['id'],gpus=[gpu],session=session,status='starting',time=now(),command=cmd)
            launched.append(entry);write_json(path,launched)
            command='cd '+shlex.quote(str(CODE))+' && source scripts/hd1_env.sh && '+shlex.join(cmd)
            try:subprocess.run(['tmux','new-session','-d','-s',session,command],check=True)
            except Exception:
                entry['status']='launch_failed';write_json(path,launched);raise
            entry['status']='launched';write_json(path,launched);counts[gpu]=0
            event('launched',job=job['id'],gpu=gpu,session=session)
        time.sleep(interval)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['setup','queue','worker'])
    p.add_argument('--study',type=Path,default=STUDY);p.add_argument('--interval',type=int,default=180)
    p.add_argument('--job');p.add_argument('--gpus');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.action=='setup':print(json.dumps(setup(a.study),indent=2))
    elif a.action=='worker':
        # Reuse the established checkpoint evaluator and worker state machine.
        # These substitutions affect this process only, not the live old queue.
        sweep.training_command=training_command;sweep.code_hashes=code_hashes
        sweep.worker(a.study,a.job,a.gpus,a.resume)
    else:
        try:queue(a.study,a.interval)
        except Exception as exc:
            write_json(a.study/'setup/queue_status.json',dict(time=now(),phase='failed',error=str(exc)));raise


if __name__=='__main__':main()
