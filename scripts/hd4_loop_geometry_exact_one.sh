#!/usr/bin/env bash
set -uo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
gpu="$1"
loops="$2"
label="$3"
shift 3
export CUDA_VISIBLE_DEVICES="$gpu"
export HF_HUB_OFFLINE=1
out="$RAVEN_STORAGE/studies/hd4_loop_geometry_exact_20261129/$label"
mkdir -p "$out"
python -u -m llama_pair.loop_geometry_exact \
  --model-dir "$RAVEN_STORAGE/llama32_pair_20261129/models/recurrent" \
  --data-dir "$RAVEN_STORAGE/llama32_pair_20261129/data/gsm8k" \
  --output "$out" --loops "$loops" "$@" > "$out/run.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$out/exit_code"
exit "$rc"
