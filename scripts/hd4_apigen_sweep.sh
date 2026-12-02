#!/usr/bin/env bash
set -uo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
export HF_HUB_OFFLINE=1
root="$RAVEN_STORAGE/studies/apigen_sweep_20261201"
mkdir -p "$root/setup"
python -u -m llama_pair.apigen.sweep queue --study "$root" --interval 180 >> "$root/setup/queue.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$root/setup/queue.exit"
exit "$rc"
