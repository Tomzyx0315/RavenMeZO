#!/usr/bin/env bash
set -uo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
export HF_HUB_OFFLINE=1
label=$1
export CUDA_VISIBLE_DEVICES=$2
shift 2
out="$RAVEN_STORAGE/diagnostics/hd4_20261129/$label"
mkdir -p "$out"
args=()
if [[ "$label" == "full" || "$label" == "mezo" ]]; then
  args+=(--checkpoint "$RUN_ROOT/gsm8k_${label}_seed42/step_001306.pt")
fi
python -u -m raven_mezo.curvature_diagnostic --model-dir "$MODEL_DIR" \
  --data-dir "$DATA_DIR" --label "$label" --output "$out" "${args[@]}" "$@" \
  > "$out/run.log" 2>&1
status=$?
printf '%s\n' "$status" > "$out/exit_code"
exit "$status"
