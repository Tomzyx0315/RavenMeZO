#!/usr/bin/env bash
set -euo pipefail
family=${1:?dense or recurrent}
gpu=${2:?GPU index}
rank=${3:-0}
world=${4:-1}
case "$family" in dense|recurrent) ;; *) exit 2 ;; esac
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
study="$RAVEN_STORAGE/studies/apigen_20261130"
mkdir -p "$study/baseline/$family"
export CUDA_VISIBLE_DEVICES="$gpu"
set +e
python -u -m llama_pair.apigen.evaluate \
  --family "$family" \
  --model-dir "$RAVEN_STORAGE/llama32_pair_20261129/models/$family" \
  --data-dir "$study/data" --output "$study/baseline/$family" \
  --rank "$rank" --world-size "$world" \
  > "$study/baseline/$family/run_rank${rank}.log" 2>&1
code=$?
printf '%s\n' "$code" > "$study/baseline/$family/exit_rank${rank}"
exit "$code"
