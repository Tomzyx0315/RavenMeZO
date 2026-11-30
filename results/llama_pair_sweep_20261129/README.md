# Completed Llama pair sweep — 2026-11-30 18:04 +08:00

The queue completed successfully at 17:38:59 +08:00. All 20 new training/evaluation pipelines finished with exit code 0. Four baselines were reused, giving 24 configurations and 72 fully evaluated epoch checkpoints. All eight hd-4 GPUs were idle when checked at 18:04. No new experiments were launched during this result check.

One training seed (42), 3 epochs, global batch 16. Accuracy is on all 512 GSM8K dev examples with the established greedy 1024-token evaluation; the official test set remains unused. The table selects the best learning rate and epoch within the completed grid for each method/model.

| Method | Ordinary Llama | Recurrent Llama, 4 loops |
|---|---:|---:|
| Initial model | 38.28% (196/512) | 42.58% (218/512) |
| Full FO + AdamW | 48.63% (249/512; lr 3e-06, epoch 3) | 54.69% (280/512; lr 3e-06, epoch 3) |
| MeZO + SGD | 38.09% (195/512; lr 3e-06, epoch 3) | 45.51% (233/512; lr 1e-06, epoch 2) |
| MeZO + momentum 0.9 | 37.89% (194/512; lr 3e-07, epoch 3) | 44.92% (230/512; lr 1e-07, epoch 2) |
| MeZO + AdamW | 39.06% (200/512; lr 3e-06, epoch 3) | 44.34% (227/512; lr 1e-05, epoch 3) |

Full FO remains best for both models, with lr 3e-6 at epoch 3. Initial-to-best gains are 10.35 percentage points for ordinary Llama and 12.11 points for recurrent Llama. Full FO lr 3e-5 peaks at only 40.63% / 45.70%.

Recurrent MeZO-SGD lr 1e-6 at epoch 2 reaches 45.51%, 15 additional correct answers (+2.93 points) over the initial model. Momentum peaks at 44.92%; AdamW at 44.34%. AdamW’s recurrent optimum lies at the upper grid boundary (1e-5), so this grid does not establish its globally optimal learning rate. Ordinary-model MeZO remains close to its initial score; AdamW’s best gains only four correct answers (+0.78 points).

Momentum with a tenfold smaller learning rate has nearly the same CE trajectory as SGD. Validation CE alone does not order generation accuracy: recurrent SGD lr 1e-5 finishes at CE 1.0574 and 29.10%, while lr 1e-6 finishes at CE 1.3729 and 44.53%.

## Complete checkpoint scores

| Run | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| recurrent_full | 49.22% | 49.41% | 51.17% |
| recurrent_mezo | 33.40% | 28.71% | 29.10% |
| dense_full | 44.14% | 46.88% | 45.70% |
| dense_mezo | 26.17% | 28.71% | 29.30% |
| recurrent_mezo_sgd_lr1e-6 | 44.73% | 45.51% | 44.53% |
| dense_mezo_sgd_lr1e-6 | 37.70% | 36.72% | 36.33% |
| recurrent_mezo_momentum_lr1e-7 | 44.14% | 44.92% | 43.95% |
| dense_mezo_momentum_lr1e-7 | 37.11% | 36.91% | 37.11% |
| recurrent_mezo_adamw_lr1e-6 | 42.58% | 42.58% | 42.58% |
| dense_mezo_adamw_lr1e-6 | 37.70% | 38.28% | 38.48% |
| recurrent_full_adamw_lr3e-6 | 49.41% | 53.52% | 54.69% |
| dense_full_adamw_lr3e-6 | 42.58% | 45.51% | 48.63% |
| recurrent_mezo_sgd_lr3e-6 | 39.65% | 40.23% | 40.23% |
| dense_mezo_sgd_lr3e-6 | 33.20% | 36.52% | 38.09% |
| recurrent_mezo_momentum_lr3e-7 | 41.02% | 40.82% | 40.62% |
| dense_mezo_momentum_lr3e-7 | 33.59% | 37.11% | 37.89% |
| recurrent_mezo_adamw_lr3e-6 | 43.36% | 42.77% | 43.16% |
| dense_mezo_adamw_lr3e-6 | 38.67% | 38.48% | 39.06% |
| recurrent_full_adamw_lr3e-5 | 37.89% | 43.95% | 45.70% |
| dense_full_adamw_lr3e-5 | 35.74% | 40.04% | 40.62% |
| recurrent_mezo_momentum_lr1e-6 | 33.98% | 29.10% | 27.54% |
| dense_mezo_momentum_lr1e-6 | 25.20% | 28.52% | 28.12% |
| recurrent_mezo_adamw_lr1e-5 | 43.16% | 43.75% | 44.34% |
| dense_mezo_adamw_lr1e-5 | 37.70% | 36.72% | 36.91% |

## Gradient and memory statistics

All recorded training losses and gradient norms are finite. Gradient medians are statistics from separate training trajectories, not same-point relative estimation errors.

| Run | Gradient norm median | Maximum | Peak GPU allocation GiB |
|---|---:|---:|---:|
| recurrent_full | 3.675 | 12.08 | 17.17 |
| recurrent_mezo | 2.229e+05 | 1.73e+06 | 7.13 |
| dense_full | 3.447 | 11.65 | 15.62 |
| dense_mezo | 2.283e+05 | 1.908e+06 | 7.55 |
| recurrent_mezo_sgd_lr1e-6 | 3.097e+05 | 1.622e+06 | 7.13 |
| dense_mezo_sgd_lr1e-6 | 2.962e+05 | 1.892e+06 | 7.55 |
| recurrent_mezo_momentum_lr1e-7 | 3.084e+05 | 1.624e+06 | 12.29 |
| dense_mezo_momentum_lr1e-7 | 2.967e+05 | 1.891e+06 | 13.13 |
| recurrent_mezo_adamw_lr1e-6 | 3.135e+05 | 1.627e+06 | 17.45 |
| dense_mezo_adamw_lr1e-6 | 2.987e+05 | 1.889e+06 | 18.73 |
| recurrent_full_adamw_lr3e-6 | 3.998 | 12.4 | 17.17 |
| dense_full_adamw_lr3e-6 | 3.629 | 12.11 | 15.62 |
| recurrent_mezo_sgd_lr3e-6 | 2.934e+05 | 1.649e+06 | 7.13 |
| dense_mezo_sgd_lr3e-6 | 2.864e+05 | 1.898e+06 | 7.55 |
| recurrent_mezo_momentum_lr3e-7 | 2.93e+05 | 1.64e+06 | 12.29 |
| dense_mezo_momentum_lr3e-7 | 2.842e+05 | 1.893e+06 | 13.13 |
| recurrent_mezo_adamw_lr3e-6 | 3.115e+05 | 1.626e+06 | 17.45 |
| dense_mezo_adamw_lr3e-6 | 2.941e+05 | 1.889e+06 | 18.73 |
| recurrent_full_adamw_lr3e-5 | 2.949 | 11.75 | 17.17 |
| dense_full_adamw_lr3e-5 | 2.803 | 10.72 | 15.62 |
| recurrent_mezo_momentum_lr1e-6 | 2.212e+05 | 1.739e+06 | 12.29 |
| dense_mezo_momentum_lr1e-6 | 2.289e+05 | 1.89e+06 | 13.13 |
| recurrent_mezo_adamw_lr1e-5 | 3.069e+05 | 1.623e+06 | 17.45 |
| dense_mezo_adamw_lr1e-5 | 2.942e+05 | 1.889e+06 | 18.73 |

## Completed geometry diagnostics

All 13 measurements passed the configured numerical, convergence and sampling-precision checks. The quantity is the fixed-checkpoint, pointwise GGN rank tr(G)/lambda_max(G).

| Loops | All parameters | Shared loop parameters | All parameters, sample index 21 omitted |
|---:|---:|---:|---:|
| 1 | 61.40 | 89.48 | not measured |
| 2 | 58.42 | 69.61 | not measured |
| 4 | 28.72 | 28.76 | 41.67 |
| 8 | 3.05 | 2.96 | 19.54 |
| 16 | 2.37 | 2.30 | 24.37 |

The paired leave-one-out trend is 41.67 -> 19.54 -> 24.37 for 4/8/16 loops. Thus increasing loop count does not produce a monotonic decrease on this sample. The original extremely low ranks at 8/16 loops depend strongly on one example. Confidence intervals in the raw summaries quantify trace-probe uncertainty conditional on these examples and estimated eigenvalues.

## Generation behavior

At the best recurrent FO checkpoint, 503/512 sequences stop at EOS and none continue to a next-question header. At the best recurrent MeZO-SGD checkpoint, 187 stop at EOS, 234 at a next-question header and 91 hit the length limit. These are observed output-behavior differences, not a causal attribution of the accuracy gap.

## Records

Final complete configuration, validation CE, generation summaries and gradient statistics: `final_snapshot_20261130_1804.json`. Best settings and completion summary: `final_summary.json`. The earlier 18-run full training traces are in `snapshot_20261130_0939.json`; the last two FO training traces are in `dense_full_adamw_lr3e-5_metrics.jsonl` and `recurrent_full_adamw_lr3e-5_metrics.jsonl`.

[Protocol and queue settings](../../docs/llama_pair_sweep.md). [Earlier progress snapshot](README_20261130_0939.md). Checkpoints and full raw generations remain under `/data_fs/zhangyuxuan/RavenMeZO/studies/llama_pair_sweep_20261129/`.
