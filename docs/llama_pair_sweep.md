# Llama pair learning-rate and optimizer sweep — 2026-11-29

Status at 2026-11-30 18:04 +08:00: completed, 20 new runs plus four reused baselines, all 72 epoch checkpoints evaluated. [Final results](../results/llama_pair_sweep_20261129/README.md). Queue sections below describe the execution policy, not a currently waiting queue.

Two pinned mathematics-continued-pretrained checkpoints are compared: ordinary Llama-3.2 and recurrent Llama-3.2 at fixed four loops. Each new run starts from the released checkpoint. The existing tokenized GSM8K splits, model snapshots and environment are reused. No truncated/Hybrid arms are added.

## Grid

| Method | Optimizer | Peak learning rates per model |
|---|---|---|
| Full FO | AdamW | 3e-6, **1e-5 reused**, 3e-5 |
| MeZO | SGD | 1e-6, 3e-6, **1e-5 reused** |
| MeZO | SGD with momentum 0.9 | 1e-7, 3e-7, 1e-6 |
| MeZO | AdamW | 1e-6, 3e-6, 1e-5 |

There are 20 new runs (10 configurations × 2 models) and four reused baseline runs. Baseline reuse checks actual saved hyperparameters, dataset fingerprint and all three complete checkpoints. Reuse is not inferred from a directory name alone.

Momentum is standard unnormalized SGD momentum: `m_t = 0.9*m_(t-1) + ghat_t`, `theta -= lr*m_t`, with no dampening or Nesterov. Its grid is one tenth the plain SGD rates because a persistent gradient accumulates by approximately a factor of 10. AdamW uses betas (0.9, 0.999), epsilon 1e-8, weight decay 0, bias correction, and the same estimated gradient ghat=c*z.

The queue interleaves recurrent/dense for each condition. First tier: lower-rate SGD, momentum, AdamW, and full FO; then the middle/higher rates. `plan.json` records the exact order and immutable settings.

## Shared settings

- 6,961 train examples; 512 dev; test split untouched.
- 3 epochs / 1,306 optimizer steps; global batch 16, microbatch 1.
- 3% warmup then linear decay; training seed 42, state seed 23817, direction seed 12345.
- FP32; TF32 disabled; weight decay 0; no gradient clipping or norm matching.
- MeZO epsilon 1e-3, one Gaussian direction and one positive/negative probe pair per global optimizer batch. Optimizer sweeps do not change the estimator or add perturbation directions.
- Only final-loop answer-token CE is supervised; no auxiliary intermediate loss.
- Save checkpoints and full-dev CE at steps 436, 872, 1306. Save optimizer state for continuation.
- Evaluate all three checkpoints on all 512 dev examples, greedy decoding, 1,024-token maximum, EOS/next-question stopping, state seed 98412. Record 256-token prefix accuracy from the same generation trajectory.
- Compare/tune using dev generation accuracy; no automatic test-set selection/evaluation.

Full FO remains two-GPU FSDP AdamW. MeZO variants use one GPU. `StreamingZO` reconstructs each parameter's estimated gradient from the same seed, applies an ordinary optimizer update, then discards that gradient. Momentum/Adam states remain on GPU; a complete .grad vector is not allocated. The original optimizer-free SGD update path is unchanged. Tests compare updates to PyTorch SGD/AdamW across changing learning rates, zero/negative directional coefficients and state restoration.

## Queue policy

Queue session: `llama-pair-sweep-queue`. It waits for the existing Llama pair final evaluations and all main/leave-one-out loop-geometry measurements. New training does not interrupt these tasks.

Then poll every 180 seconds. A GPU must have no compute process, memory usage <=256 MiB, and utilization <=5%, on two consecutive observations. GPUs reserved by a live sweep session are excluded even between training/evaluation subprocesses. Recheck immediately before launching. Full FO requires two ready GPUs; MeZO requires one.

One controller holds a filesystem lock. Launch intent is saved before tmux creation to prevent duplicate jobs after restart. A failed validation, failed dependency, failed job or disappeared job session stops further dispatch and records the cause. Already-running jobs continue. Model/data and validated code hashes are pinned in the plan. All runs are independently resumable; new grid runs do not overwrite earlier results.

## Paths

- Code/environment: `/data/zhangyuxuan/RavenMeZO` (existing environment reused).
- Model/data source: `/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129`.
- New checkpoints, optimizer states, logs and evaluations: `/data_fs/zhangyuxuan/RavenMeZO/studies/llama_pair_sweep_20261129`.
- Plan: `plan.json`; queue state: `setup/queue_status.json`; history: `setup/queue_events.jsonl`; per-run state: `runs/<job_id>/status.json`.
- Code: `llama_pair/sweep.py`, `llama_pair/zo_optimizer.py`, updated `llama_pair/train.py`; launch: `scripts/hd4_llama_pair_sweep.sh`.

## Actual-model validation

Two consecutive full-batch steps on the longest training example (469 tokens), so the second forward includes initialized persistent optimizer states:

| Model | MeZO momentum peak GiB | MeZO AdamW peak GiB |
|---|---:|---:|
| Ordinary Llama | 13.13 | 18.73 |
| Recurrent Llama, four loops | 12.29 | 17.45 |

All four acceptance runs passed finite-state checks. The existing suite passed 70 tests (four CUDA-only tests skipped in the CPU test run); the final targeted optimizer/queue tests also pass. Historical FSDP validation and existing successful full-FO runs remain available in the base experiment setup.
