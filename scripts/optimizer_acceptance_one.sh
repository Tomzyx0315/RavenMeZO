#!/usr/bin/env bash
set -uo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
export CUDA_VISIBLE_DEVICES="$1"
export HF_HUB_OFFLINE=1
family="$2"
optimizer="$3"
root="$RAVEN_STORAGE/studies/llama_pair_sweep_20261129/setup/acceptance_${family}_${optimizer}"
mkdir -p "$root"
python -u -m llama_pair.optimizer_acceptance --family "$family" --optimizer "$optimizer" \
  --base-storage "$RAVEN_STORAGE/llama32_pair_20261129" --output "$root" > "$root/run.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$root/exit_code"
exit "$rc"
