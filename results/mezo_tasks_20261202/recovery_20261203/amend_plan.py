import copy,json,shutil,subprocess
from pathlib import Path
from llama_pair.mezo_tasks.queue import STUDY,code_hashes,grid
from llama_pair.sweep import now,write_json
from scripts.hd1_queue import session_exists

root=STUDY;archive=root/'setup/recovery_20261203'
if session_exists('mezo-tasks-queue'):raise RuntimeError('Stop the old queue before amending')
assert '32 passed' in (archive/'cpu_tests.log').read_text()
old=json.loads((root/'plan.json').read_text());new=copy.deepcopy(old)
assert old==json.loads((archive/'plan_before.json').read_text())
new['code_hashes']=code_hashes()
new['resume_code_hashes']=[old['code_hashes']]
new['revision']=2
new['revised_at']=now()
new['revision_reason']='Add FO 1e-6 and 3e-6, resume interrupted dense FO, use Gloo for checkpoint I/O synchronization'
new['checkpoint_io']='Gloo CPU barrier, 60-minute timeout; GPU collectives synchronized before disk writes'
new['jobs']=grid()
failed='sst2_dense_full_1e-05'
resume=next(j for j in new['jobs'] if j['id']==failed)
resume.update(resume=True,resume_step=500,resume_checkpoint=str(root/'runs'/failed/'train/step_000500'),
              resume_validation=str(archive/'checkpoint_verified.json'))
new['jobs'].insert(0,dict(id='checkpoint_io_acceptance',kind='tiny',stage=0,gpu_count=2))
# Preserve stages, and dispatch the interrupted trajectory before new FO jobs.
new['jobs'].remove(resume)
where=next(i for i,j in enumerate(new['jobs']) if j['stage']==2)
new['jobs'].insert(where,resume)
assert len(new['jobs'])==36 and len({j['id'] for j in new['jobs']})==36
launchfile=root/'setup/launches.json'
launched=json.loads(launchfile.read_text());write_json(archive/'launches_before.json',launched)
for name in ['status.json','exit_code']:
    shutil.copy2(root/'runs'/failed/name,archive/('interrupted_'+name))
assert not session_exists('mezo-tasks-'+failed)
launched=[x for x in launched if x['id']!=failed]
for item in launched:
    rc=root/'runs'/item['id']/'exit_code'
    if rc.exists():
        assert rc.read_text().strip()=='0',item
        item['status']='completed'
    else:
        assert session_exists(item['session']),item
        item['status']='launched'
write_json(launchfile,launched)
write_json(root/'plan.json',new)
write_json(root/'setup/cpu_tests.json',dict(status='passed',time=now(),tests=32,code_hashes=new['code_hashes'],
    log=str(archive/'cpu_tests.log'),command='CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider llama_pair/tests/test_mezo_tasks.py llama_pair/tests/test_pair.py'))
write_json(archive/'amendment.json',dict(time=now(),old_hashes=old['code_hashes'],new_hashes=new['code_hashes'],
    added_jobs=[j['id'] for j in new['jobs'] if j['id'] not in {x['id'] for x in old['jobs']}],resume_job=resume,
    preserved_live_jobs=[x['id'] for x in launched if x['status']=='launched']))
print(json.dumps(dict(jobs=len(new['jobs']),live=[x['id'] for x in launched if x['status']=='launched'])))
