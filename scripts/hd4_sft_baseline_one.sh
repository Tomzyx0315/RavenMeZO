#!/usr/bin/env bash
set -euo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
export HF_HUB_OFFLINE=1
kind=${1:?eval or train}
label=${2:?label}
export CUDA_VISIBLE_DEVICES=${3:?GPU}
shift 3
study="$RAVEN_STORAGE/studies/hd4_sft_baseline_20261129"
out="$study/$label"
mkdir -p "$out"
exec > "$out/run.log" 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$out/exit_code"' EXIT
if [[ "$kind" == eval ]]; then
  args=()
  if [[ "$label" != initial ]]; then
    args+=(--checkpoint "$RUN_ROOT/gsm8k_${label}_seed42/step_001306.pt")
  fi
  python -u -m raven_mezo.generation_audit --label "$label" \
    --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --output "$out/eval" "${args[@]}" "$@"
elif [[ "$kind" == train ]]; then
  lr=${1:?learning rate}
  python -u -m raven_mezo.train --mode full --optimizer adamw --lr "$lr" \
    --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --output "$out/train" \
    --epochs 3 --batch-size 16 --micro-batch-size 1 --seed 42 \
    --state-seed 23817 --warmup-fraction 0.03 --weight-decay 0 --clip 0 \
    --generation-samples 0 --eval-every 436 --save-every 436 --keep-checkpoints 3
  for step in 000436 000872 001306; do
    python -u -m raven_mezo.generation_audit --label "${label}_step_${step}" \
      --checkpoint "$out/train/step_${step}.pt" --model-dir "$MODEL_DIR" \
      --data-dir "$DATA_DIR" --output "$out/eval_step_${step}"
  done
else
  printf 'Unknown kind: %s\n' "$kind" >&2
  exit 2
fi
