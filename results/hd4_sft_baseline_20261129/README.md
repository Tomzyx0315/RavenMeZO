# GSM8K SFT baseline — hd-4, 2026-11-29

Snapshot: 2026-11-29T21:15:18.617796+08:00. All eight pipelines completed successfully. All scores below use the same 512 development examples, greedy generation, and next_question_v1 scoring. The 256-token score uses the prefix of the same 1,024-token trajectory. The official test set has not been evaluated.

| Previous checkpoint | 256 tokens | 1,024 tokens |
|---|---:|---:|
| initial | 38.67% | 43.75% |
| full | 35.74% | 35.16% |
| truncated | 23.05% | 23.05% |
| mezo | 33.40% | 32.62% |
| hybrid | 22.46% | 21.88% |

The four previously trained checkpoints used SGD at learning rate 1e-5. New full-FO runs use AdamW.

| AdamW learning rate | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| 1e-5 | 42.38% | 45.90% | 45.90% |
| 3e-5 | 34.77% | 41.02% | 43.95% |
| 1e-4 | 21.09% | 33.20% | 34.96% |

Best observed answer accuracy: AdamW 1e-5, epochs 2 and 3, 235/512 (45.90%), versus initial 224/512 (43.75%). This is an 11-answer / 2.15 percentage-point difference in one seed; it does not establish a robust improvement. Lowest validation token CE is at epoch 1 for AdamW 1e-5 (0.4269), while answer accuracy peaks later.

All three runs use full FO, 3 epochs / 1,306 steps, global batch 16, microbatch 1, FP32, 3% warmup, linear decay, weight decay 0, no clipping, seed 42. Only the AdamW learning rate was swept. MeZO has not received a matching hyperparameter sweep.

`results_snapshot.json` includes evaluation configurations, per-example correctness/length/stop reasons, training metrics, and gradient/memory/timing summaries. Original completions and checkpoints remain on the server.

Server: `/data_fs/zhangyuxuan/RavenMeZO/studies/hd4_sft_baseline_20261129/`. See [protocol](../../docs/hd4_sft_baseline.md) and `setup/` for initial verification and launch records.
