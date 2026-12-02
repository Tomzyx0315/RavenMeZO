#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 8 ]]; then
  echo 'Usage: bash scripts/hd4_apigen_baseline_all.sh GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7' >&2
  exit 2
fi
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
study="$RAVEN_STORAGE/studies/apigen_20261130"
mkdir -p "$study/baseline"
exec 9>"$study/baseline/launcher.lock"
flock -n 9 || exit 3
# Run only after two idle observations; check once again immediately before launch.
python - "$@" <<'PY'
import subprocess,sys,json,datetime
indices=list(map(int,sys.argv[1:]))
assert len(set(indices))==8, 'GPU indices must be distinct'
read=lambda q: subprocess.check_output(['nvidia-smi',q,'--format=csv,noheader,nounits'],text=True)
gpus={}
for line in read('--query-gpu=index,uuid,memory.used,utilization.gpu').splitlines():
    i,u,m,v=map(str.strip,line.split(','));gpus[int(i)]=(u,int(m),int(v))
busy={line.split(',')[0].strip() for line in read('--query-compute-apps=gpu_uuid,pid').splitlines()}
for i in indices:
    u,m,v=gpus[i]
    assert u not in busy and m<=256 and v<=5, f'GPU {i} is busy; no evaluation launched'
print(json.dumps({'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpus':indices}),flush=True)
PY
gpus=("$@")
pids=()
for rank in 0 1 2 3; do
  bash scripts/hd4_apigen_baseline_one.sh dense "${gpus[$rank]}" "$rank" 4 &
  pids+=("$!")
  bash scripts/hd4_apigen_baseline_one.sh recurrent "${gpus[$((rank+4))]}" "$rank" 4 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
for family in dense recurrent; do
  python -m llama_pair.apigen.evaluate --collect "$study/baseline/$family" || status=1
done
printf '%s\n' "$status" > "$study/baseline/launcher.exit"
exit "$status"
