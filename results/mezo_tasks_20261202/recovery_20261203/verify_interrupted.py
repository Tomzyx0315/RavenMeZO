"""Read every saved tensor before continuing the interrupted FO trajectory."""
import json,time
from pathlib import Path
import torch

root=Path('/data_fs/zhangyuxuan/RavenMeZO/studies/mezo_tasks_20261202')
run=root/'runs/sst2_dense_full_1e-05/train'
checkpoint=run/'step_000500'
report=root/'setup/recovery_20261203/checkpoint_verified.json'
started=time.monotonic();torch.set_num_threads(2)
marker=json.loads((checkpoint/'complete.json').read_text())
assert marker==dict(completed_steps=500,world_size=2,optimizer=True)
assert json.loads((run/'selection.json').read_text())['latest_step']==500
saved=torch.load(checkpoint/'model.pt',map_location='cpu',weights_only=False)
assert saved['completed_steps']==500
assert saved['config']==json.loads((run/'config.json').read_text())
assert saved['config']['family']=='dense' and saved['config']['mode']=='full' and saved['config']['lr']==1e-5
assert saved['config']['data_sha256']==json.loads((root/'plan.json').read_text())['datasets']['sst2']['sha256']
count=0
for name,tensor in saved['model'].items():
    assert torch.isfinite(tensor).all(),name
    count+=tensor.numel()
assert count==1498482688,count
del saved
optimizers=[]
for rank in range(2):
    path=checkpoint/f'optimizer_rank{rank:03d}.pt'
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['state']
    count=0
    for parameter,item in state['state'].items():
        assert int(item['step'])==500,(rank,parameter,item['step'])
        assert item['exp_avg'].shape==item['exp_avg_sq'].shape
        for value in item.values():
            if torch.is_tensor(value):assert torch.isfinite(value).all()
        count+=item['exp_avg'].numel()
    optimizers.append(dict(rank=rank,parameters=count,state_entries=len(state['state']),bytes=path.stat().st_size))
    del state
report.write_text(json.dumps(dict(status='passed',checkpoint=str(checkpoint),step=500,optimizers=optimizers,
    seconds=time.monotonic()-started,model_parameters=1498482688),indent=2)+'\n')
print(report.read_text(),flush=True)
