#!/usr/bin/env bash
set -euo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
study="$RAVEN_STORAGE/studies/apigen_20261130"
set +e
python -u -m llama_pair.apigen.prepare \
 --raw "$study/raw/xlam_function_calling_60k.json" \
 --model-root "$RAVEN_STORAGE/llama32_pair_20261129/models" \
 --output "$study/data" > "$study/setup/prepare.log" 2>&1
code=$?
printf '%s\n' "$code" > "$study/setup/prepare.exit"
exit "$code"
