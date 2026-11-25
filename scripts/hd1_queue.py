"""Wait for idle GPUs, run preflight, then launch the four explicitly configured arms."""
import argparse
import csv
from datetime import datetime
import fcntl
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

CODE = Path('/data/zhangyuxuan/RavenMeZO')
STORAGE = Path('/data_fs/zhangyuxuan/RavenMeZO')
SETUP = STORAGE/'setup'
MODES = ['full', 'truncated', 'mezo', 'hybrid']


def snapshot():
    command = ['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits']
    rows = list(csv.reader(io.StringIO(subprocess.check_output(command, text=True))))
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                         '--format=csv,noheader,nounits'], text=True)
    active = {row[0].strip() for row in csv.reader(io.StringIO(processes)) if row}
    gpus = []
    for index, uuid, memory, utilization in rows:
        memory, utilization = int(memory), int(utilization)
        gpus.append(dict(index=int(index), uuid=uuid.strip(), memory_mib=memory,
                         utilization=utilization, active=uuid.strip() in active,
                         idle=uuid.strip() not in active and memory <= 256 and utilization <= 5))
    return gpus


def emit(path, event, **kwargs):
    record = dict(time=datetime.now().astimezone().isoformat(), event=event, **kwargs)
    with path.open('a') as f:
        f.write(json.dumps(record)+'\n')
    print(json.dumps(record), flush=True)


def assign_pairs(ready, pending, reserved=()):
    available = sorted(set(ready) - set(reserved))
    return [(mode, available[2*i:2*i+2])
            for i, mode in enumerate(pending[:len(available)//2])]


def session_exists(name):
    return subprocess.run(['tmux', 'has-session', '-t', name],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def save_launches(records):
    path = SETUP/'launched.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(records, indent=2)+'\n')
    temporary.replace(path)


def checked_preflight(mode, gpu, distributed=False):
    suffix = '2gpu' if distributed else '1gpu'
    report = SETUP/f'acceptance_{suffix}_{mode}.json'
    log = SETUP/f'acceptance_{suffix}_{mode}.log'
    command = [sys.executable]
    if distributed:
        command += ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2']
    command += ['-m', 'raven_mezo.acceptance', '--mode', mode,
                '--model-dir', os.environ['MODEL_DIR'], '--data-dir', os.environ['DATA_DIR'],
                '--output', str(report), '--steps', '3']
    with log.open('w') as f:
        subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), cwd=CODE,
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    result = json.loads(report.read_text())
    if result['status'] != 'passed':
        raise RuntimeError(f'Preflight failed: {report}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('preflight', 'train'))
    p.add_argument('--interval', type=int, default=180)
    args = p.parse_args()
    if socket.gethostname() != 'autodl-container-af924098ea-16b02add':
        raise RuntimeError('This deployment targets hd-1 only')
    lock = (SETUP/f'{args.stage}.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    events = SETUP/f'{args.stage}_events.jsonl'
    consecutive = {}
    launch_file = SETUP/'launched.json'
    launched = json.loads(launch_file.read_text()) if launch_file.exists() else []
    while True:
        if not (SETUP/'model_download.json').exists():
            if (SETUP/'model_download.exit').exists() and (SETUP/'model_download.exit').read_text().strip() != '0':
                raise RuntimeError('Model download failed')
            emit(events, 'waiting_for_model')
            time.sleep(min(args.interval, 30))
            continue
        if args.stage == 'train' and not (SETUP/'preflight_passed.json').exists():
            if (SETUP/'preflight_failed.json').exists():
                raise RuntimeError('Preflight failed; training will not start')
            emit(events, 'waiting_for_preflight')
            time.sleep(args.interval)
            continue
        gpus = snapshot()
        reserved = {int(gpu) for job in launched if session_exists(job['session'])
                    for gpu in job['gpu'].split(',')}
        for g in gpus:
            consecutive[g['index']] = consecutive.get(g['index'], 0) + 1 if g['idle'] and g['index'] not in reserved else 0
        ready = [g['index'] for g in gpus if consecutive[g['index']] >= 2]
        emit(events, 'gpu_check', gpus=gpus, ready=ready)
        if args.stage == 'preflight' and ready:
            gpu = str(ready[0])
            emit(events, 'preflight_start', gpu=gpu)
            try:
                for mode in MODES:
                    checked_preflight(mode, gpu)
                    emit(events, 'mode_passed', mode=mode, gpu=gpu)
                (SETUP/'preflight_passed.json').write_text(json.dumps(dict(gpu=gpu, modes=MODES))+'\n')
            except Exception as exc:
                (SETUP/'preflight_failed.json').write_text(json.dumps(dict(error=str(exc)))+'\n')
                raise
            return
        if args.stage == 'train':
            pending = [mode for mode in MODES if mode not in {job['mode'] for job in launched}]
            for mode, pair_ids in assign_pairs(ready, pending, reserved):
                pair = ','.join(str(gpu) for gpu in pair_ids)
                name = f'raven-{mode}-20261124'
                if session_exists(name):
                    raise RuntimeError(f'Existing unregistered session: {name}; refusing duplicate launch')
                command = f'bash {CODE}/scripts/hd1_train_one.sh {mode} {pair}'
                job = dict(mode=mode, gpu=pair, session=name, status='starting',
                           time=datetime.now().astimezone().isoformat())
                # Persist before launching so a queue restart cannot duplicate a run.
                launched.append(job)
                save_launches(launched)
                try:
                    subprocess.run(['tmux', 'new-session', '-d', '-s', name, command], check=True)
                    job['status'] = 'launched'
                except Exception:
                    job['status'] = 'launch_failed'
                    save_launches(launched)
                    raise
                save_launches(launched)
                emit(events, 'launched', sessions=[job])
                for gpu in pair_ids:
                    consecutive[gpu] = 0
            if {job['mode'] for job in launched} >= set(MODES):
                emit(events, 'all_scheduled', sessions=launched)
                return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
