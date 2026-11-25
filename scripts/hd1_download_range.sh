#!/usr/bin/env bash
set -euo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
exec > "$RAVEN_STORAGE/setup/model_download_range.log" 2>&1
finish() {
  status=$?
  printf '%s\n' "$status" > "$RAVEN_STORAGE/setup/model_download.exit"
}
trap finish EXIT
for attempt in 1 2 3; do
  if python scripts/download_weights_range.py; then
    exit 0
  fi
  printf 'Download attempt %s failed; resuming completed chunks.\n' "$attempt"
  sleep 20
done
exit 1
