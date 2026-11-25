#!/usr/bin/env bash
set -euo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
mode="${1:?mode}"
export CUDA_VISIBLE_DEVICES="${2:?GPU pair}"
mkdir -p "$RUN_ROOT"
exec > "$RUN_ROOT/${mode}.log" 2>&1
finish() {
  status=$?
  printf '%s\n' "$status" > "$RUN_ROOT/${mode}.exit"
}
trap finish EXIT
python -m torch.distributed.run --standalone --nproc_per_node=2 -m raven_mezo.acceptance \
  --mode "$mode" --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" \
  --steps 3 --output "$RAVEN_STORAGE/setup/acceptance_2gpu_${mode}.json"
NPROC=2 bash scripts/run.sh "$mode" --model-dir "$MODEL_DIR"
