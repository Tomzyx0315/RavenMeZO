#!/usr/bin/env bash
set -euo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
export HF_HUB_OFFLINE=1
python -u -m llama_pair.apigen.geometry_queue queue "$@"
