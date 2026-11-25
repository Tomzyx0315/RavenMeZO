#!/usr/bin/env bash
set -euo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
exec > "$RAVEN_STORAGE/setup/model_download.log" 2>&1
finish() {
  status=$?
  printf '%s\n' "$status" > "$RAVEN_STORAGE/setup/model_download.exit"
}
trap finish EXIT
python scripts/download_model.py
