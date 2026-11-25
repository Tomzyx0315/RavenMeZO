# hd-1 deployment — 2026-11-24

Host: `autodl-container-af924098ea-16b02add`, local SSH alias `hd` (hd-1/bj1).

Deployment checks: 26 original CPU tests, the GPU-idle predicate test, and four reduced-width
CUDA gradient-path tests passed. The 3,376,696,344-byte checkpoint finished downloading at
00:29 on November 25 and passed SHA-256 verification. All four real-weight single-GPU
acceptance runs passed by 00:32. Records are in `../results/hd1_20261124/` and
`../results/hd1_20261125/`.

| Purpose | Location |
|---|---|
| Code | `/data/zhangyuxuan/RavenMeZO` |
| Environment | `/data/zhangyuxuan/RavenMeZO/.venv` |
| Small compile/runtime caches | `/data/zhangyuxuan/RavenMeZO/.cache` |
| Frozen model snapshot | `/data_fs/zhangyuxuan/RavenMeZO/models/raven-tinyllama-rec4` |
| Prepared GSM8K | `/data_fs/zhangyuxuan/RavenMeZO/data/gsm8k` |
| Hugging Face cache | `/data_fs/zhangyuxuan/RavenMeZO/hf_cache` |
| Package download cache | `/data_fs/zhangyuxuan/RavenMeZO/downloads/pip` |
| Setup/validation logs | `/data_fs/zhangyuxuan/RavenMeZO/setup` |
| Experiment outputs | `/data_fs/zhangyuxuan/RavenMeZO/runs/gsm8k_20261124_seed42` |

The isolated venv inherits packages from `/data/zhangyuxuan/miniconda3/envs/awm`.
It reuses Python 3.10.20 and PyTorch 2.6.0+cu124; Transformers 4.51.0 and Datasets 3.6.0
are installed in the new venv. The parent environment is unchanged. This venv depends on
the parent environment continuing to exist. No environment files are placed on `/data_fs`.

`source scripts/hd1_env.sh` sets these paths. The large snapshot is pinned to the same
revision as the local experiment; `model_download.json` records the transfer and checksum.
The prepared data were copied byte-for-byte from the local repository, not split again.

## GPU policy and execution

Existing GPU jobs are left running. Preflight selects one GPU only after two idle checks
30 seconds apart. Idle means **no compute process**, memory ≤256 MiB and utilization ≤5%.
A low memory footprint alone is not considered idle.

Preflight loads real weights and checks all four modes for three updates using the actual
global batch 16 and the original 1,306-step learning-rate schedule. It also exercises the
longest training sequence (585 tokens), validates cached/uncached generation, and records
loss, gradient norms, step time and peak allocated GPU memory. These are disposable checks;
formal runs restart from the released checkpoint. Preflight does not tune learning rates.

Formal execution allocates **any two GPUs** that pass two idle checks 180 seconds apart.
It starts the next pending arm as soon as a pair is available; it does not wait for all eight.
Already running sessions reserve their pair across validation/training process transitions.
The four arms start in this order and use whichever disjoint pair is available:

| Mode | tmux session |
|---|---|
| Full gradient | `raven-full-20261124` |
| Truncated last loop | `raven-truncated-20261124` |
| MeZO | `raven-mezo-20261124` |
| First-three ZO + last FO | `raven-hybrid-20261124` |

Each pair first repeats the three-step acceptance check using two ranks/NCCL. A failed check
stops that arm. A failure is not retried automatically. Formal arguments remain those in the
README: global batch 16, SGD, LR 1e-5, three epochs, epsilon 1e-3, lambda 1, **no norm matching**.
MeZO's direction is shared across both ranks and all microbatches. Seeds and sample order
are the same across the four arms.

The queue and each job use tmux, so they survive Mac sleep or SSH disconnect. The queue
records each launch persistently and exits after scheduling all four arms; `.exit` files record each arm's final exit code. Logs/checkpoints
stay on the shared disk. `setup/*_events.jsonl` records actual queue transitions; the presence
of this document alone does not mean training has started.

## Inspect / start

```bash
cd /data/zhangyuxuan/RavenMeZO
source scripts/hd1_env.sh
tmux ls
cat "$RAVEN_STORAGE/setup/preflight_passed.json"
cat "$RAVEN_STORAGE/setup/launched.json"
tail "$RAVEN_STORAGE/setup/train_events.jsonl"
```

The formal queue entry is `python scripts/hd1_queue.py train --interval 180`, run in tmux.
Do not start a second copy: the queue uses a process lock, and existing run directories are
not overwritten. Stop the queue session before stopping jobs if an urgent task needs GPUs.
