"""Launch only on two consecutive idle observations, preserving existing jobs."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

from scripts.hd1_queue import snapshot,session_exists


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--storage',default='/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129')
    p.add_argument('--source-data',default='/data_fs/zhangyuxuan/RavenMeZO/data/gsm8k')
    p.add_argument('--interval',type=int,default=180)
    args=p.parse_args()
    if socket.gethostname()!='autodl-container-2ce641b020-f3493c94':
        raise RuntimeError('This queue targets hd-4 only')
    root=Path(args.storage)
    setup=root/'setup'
    setup.mkdir(parents=True,exist_ok=True)
    lock=(setup/'queue.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    launch_file=setup/'launches.json'
    launched=json.loads(launch_file.read_text()) if launch_file.exists() else []
    jobs=[(family,mode) for mode in ('full','mezo') for family in ('recurrent','dense')]
    counts={}
    def event(phase,**kwargs):
        state=dict(time=datetime.now().astimezone().isoformat(),phase=phase,**kwargs)
        with (setup/'queue_events.jsonl').open('a') as f:
            f.write(json.dumps(state)+'\n')
        temp=setup/'queue_status.tmp'
        temp.write_text(json.dumps(state,indent=2)+'\n')
        temp.replace(setup/'queue_status.json')
        print(json.dumps(state),flush=True)
    def save_launches():
        temp=launch_file.with_suffix('.tmp')
        temp.write_text(json.dumps(launched,indent=2)+'\n')
        temp.replace(launch_file)
    while True:
        gates=[root/'downloads_complete.json',setup/'tests_passed.json',setup/'fsdp_tiny/passed.json']
        if not all(path.exists() for path in gates):
            if (setup/'download.exit').exists() and (setup/'download.exit').read_text().strip()!='0':
                raise RuntimeError('Model download failed; queue will not train')
            event('waiting_for_setup',missing=[str(path) for path in gates if not path.exists()])
            time.sleep(args.interval)
            continue
        if not (root/'data/gsm8k/manifest.json').exists():
            event('preparing_identical_splits')
            with (setup/'data.log').open('w') as log:
                subprocess.run([sys.executable,'-m','llama_pair.data','--source',args.source_data,
                                '--model-root',str(root/'models'),'--output',str(root/'data/gsm8k')],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        gpus=snapshot()
        reserved={gpu for job in launched if session_exists(job['session']) for gpu in job['gpus']}
        for g in gpus:
            counts[g['index']]=counts.get(g['index'],0)+1 if g['idle'] and g['index'] not in reserved else 0
        ready=sorted(g['index'] for g in gpus if counts[g['index']]>=2)
        event('checking_gpus',gpus=gpus,ready=ready)
        for family,mode in jobs:
            if any(j['family']==family and j['mode']==mode for j in launched):
                continue
            need=2 if mode=='full' else 1
            if len(ready)<need:
                continue
            assigned=ready[:need]
            current={g['index']:g for g in snapshot()}
            if not all(current[g]['idle'] for g in assigned):
                counts.update({g:0 for g in assigned})
                ready=[g for g in ready if current[g]['idle']]
                continue
            session=f'llama-pair-{family}-{mode}'
            if session_exists(session):
                raise RuntimeError(f'Unregistered session {session}')
            command=[sys.executable,'-u','-m','llama_pair.run_job','--family',family,'--mode',mode,
                     '--gpus',','.join(map(str,assigned)),'--storage',str(root)]
            job=dict(family=family,mode=mode,gpus=assigned,session=session,status='starting',
                     time=datetime.now().astimezone().isoformat(),command=command)
            launched.append(job)
            save_launches()
            try:
                # tmux server environments can be stale; explicitly pass this queue's environment.
                env_keys=['PATH','PYTHONPATH','HF_HOME','HF_HUB_OFFLINE','HF_HUB_DISABLE_XET',
                          'TORCH_HOME','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','XDG_CACHE_HOME',
                          'TMPDIR','OMP_NUM_THREADS','TOKENIZERS_PARALLELISM']
                env_args=['env']+[f'{k}={os.environ[k]}' for k in env_keys if k in os.environ]
                shell='cd /data/zhangyuxuan/RavenMeZO && '+shlex.join(env_args+command)
                subprocess.run(['tmux','new-session','-d','-s',session,shell],check=True)
                job['status']='launched'
            except Exception:
                job['status']='launch_failed'
                save_launches()
                raise
            save_launches()
            event('launched',job=job)
            ready=ready[need:]
            counts.update({g:0 for g in assigned})
        if len(launched)==len(jobs):
            event('all_launched',jobs=launched)
            return
        time.sleep(args.interval)


if __name__=='__main__':
    main()
