#!/usr/bin/env bash
set -euo pipefail
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
study=/data_fs/zhangyuxuan/RavenMeZO/studies/mezo_tasks_20261202
test -f "$study/plan.json"
test -f "$study/setup/cpu_tests.json"
if tmux has-session -t mezo-tasks-queue 2>/dev/null; then
  echo 'MeZO task queue is already running.'
  exit 0
fi
tmux new-session -d -s mezo-tasks-queue "bash -lc 'cd /data/zhangyuxuan/RavenMeZO && source scripts/hd1_env.sh && python -m llama_pair.mezo_tasks.queue queue --study $study >> $study/setup/queue.log 2>&1'"
echo "Started mezo-tasks-queue; status: $study/setup/queue_status.json"
