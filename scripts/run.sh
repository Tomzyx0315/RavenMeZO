#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:?Usage: scripts/run.sh MODE [training options]}"
shift
python_bin="${PYTHON:-python}"
seed="${SEED:-42}"
command=("$python_bin" -m raven_mezo.train)
if [[ "${NPROC:-1}" -gt 1 ]]; then
  command=("$python_bin" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m raven_mezo.train)
fi
exec "${command[@]}" --mode "$mode" --data-dir "${DATA_DIR:-data/gsm8k}" \
  --output "${RUN_ROOT:-runs}/gsm8k_${mode}_seed${seed}" --seed "$seed" \
  --batch-size "${GLOBAL_BATCH:-16}" --micro-batch-size "${MICRO_BATCH:-1}" \
  --lr "${LR:-1e-5}" --epsilon "${EPSILON:-1e-3}" --zo-lambda "${ZO_LAMBDA:-1}" "$@"
