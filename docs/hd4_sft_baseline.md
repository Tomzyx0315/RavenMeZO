# GSM8K full-FO SFT baseline check (2026-11-29)

Purpose: check whether an ordinary full-gradient SFT baseline improves generated-answer accuracy, before expanding the four-way gradient comparison.

All files larger than source/log summaries stay in `/data_fs/zhangyuxuan/RavenMeZO/studies/hd4_sft_baseline_20261129`. Code and the reused environment stay in `/data/zhangyuxuan/RavenMeZO`.

## Existing checkpoints

Evaluate the released model and the completed full / truncated / mezo / hybrid SGD checkpoints on all 512 development examples. No test-set tuning. Greedy, four loops, state seed 98412, identical data and random-state policy across models.

Generate up to 1,024 new tokens, stopping at EOS or the first next-question header using the existing reference-independent `next_question_v1` rule. Score both the first 256 tokens and the longer answer. Record per-example outputs, generated length, stop reason, correctness at both budgets, and paired corrections/regressions.

Both budgets are prefixes of ONE generation trajectory. The existing Raven state initializer consumes random numbers according to the allocated state shape; calling independent 256- and 1,024-token generations would change s0. This paired evaluation therefore shares s0 between budgets, but is not expected to reproduce the old 64-example generations token for token. A sequence continuing beyond 256 tokens is not automatically an incomplete answer; paired correctness and final-answer markers are also recorded.

Outputs append to one `predictions.jsonl` per checkpoint and update `summary.json` atomically after every example. Re-running an identical configuration resumes completed examples; configuration mismatches are rejected.

## AdamW full-FO search

Three independent runs from the released model, learning rates `1e-5`, `3e-5`, `1e-4`. PyTorch AdamW defaults: betas `(0.9, 0.999)`, epsilon `1e-8`; weight decay 0. Keep the prior global batch 16, microbatch 1, 3 epochs / 1,306 steps, 3% warmup then linear decay, seed 42, state seed 23817, FP32 with TF32 disabled, no gradient clipping, final-loop supervision only. Every parameter receives full FO.

Keep checkpoints at steps 436, 872, 1306 (approximately one, two, three epochs). Evaluate CE on all 512 dev examples at these steps; after training, evaluate each checkpoint with the same full-development paired generation protocol. Select learning rate/checkpoint using dev accuracy, then perform a separate test evaluation later. This first search uses one training seed; it does not establish multi-seed robustness.

## Launch

Use a separate tmux session for every command, after checking that the assigned GPU is idle:

```bash
bash scripts/hd4_sft_baseline_one.sh eval initial 0
bash scripts/hd4_sft_baseline_one.sh eval full 1
bash scripts/hd4_sft_baseline_one.sh eval truncated 2
bash scripts/hd4_sft_baseline_one.sh eval mezo 3
bash scripts/hd4_sft_baseline_one.sh eval hybrid 4
bash scripts/hd4_sft_baseline_one.sh train adamw_1e-5 5 1e-5
bash scripts/hd4_sft_baseline_one.sh train adamw_3e-5 6 3e-5
bash scripts/hd4_sft_baseline_one.sh train adamw_1e-4 7 1e-4
```

Each session writes `run.log` and final `exit_code` beneath its own study subdirectory. Training checkpoints include optimizer state for continuation. Existing runs are never overwritten.
