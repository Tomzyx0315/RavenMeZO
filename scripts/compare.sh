#!/usr/bin/env bash
set -euo pipefail
for mode in full truncated mezo hybrid; do
  bash "$(dirname "$0")/run.sh" "$mode" "$@"
done
