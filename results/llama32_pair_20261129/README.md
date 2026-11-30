# Llama-3.2 paired study — 2026-11-29

Snapshot: 2026-11-29T21:15:18.617796+08:00. All four runs completed 1,306 training updates and saved checkpoints at 436, 872, and 1,306. Dense full FO / MeZO evaluation completed; recurrent MeZO final evaluation and recurrent full FO evaluation are in progress.

| Model / method | Initial | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|---:|
| dense_full | 38.28% | 44.14% | 46.88% | 45.70% |
| dense_mezo | 38.28% | 26.17% | 28.71% | 29.30% |
| recurrent_full | pending | pending | pending | pending |
| recurrent_mezo | pending | 33.40% | 28.71% | pending |

Scores: all 512 dev examples, greedy, 1,024 new-token ceiling, next_question_v1; 256-prefix scores are also archived. No test evaluation. Full FO uses AdamW; MeZO uses SGD; both lr 1e-5. Recurrent model is fixed at four loops. See [protocol](../../llama_pair/README.md) for data and pinned model revisions.

## Recurrent full-FO evaluation recovery

Training and all checkpoint writes completed. Rank 1 raised a CUDA out-of-memory error in `dist.destroy_process_group()` during NCCL shutdown. The nonzero exit prevented the generation pipeline from starting. All three complete markers, model files and optimizer shards were present.

At 21:14 +08:00, resumed only evaluation on idle GPUs 3 and 6 using `--resume --evaluate-only`; no training was repeated. Failed status/exit markers and the original traceback remain on the server. The recovery entry point checks checkpoint completion before evaluation. CUDA cache release and a barrier were added before future training shutdown; that mitigation has not yet been exercised by another full training run.

`results_snapshot.json` includes evaluation configurations and compact per-example outcomes, all training metrics and gradient/memory/timing summaries. Checkpoints and original completions remain on the server. Setup snapshots in this directory describe the earlier launch state.

Server: `/data_fs/zhangyuxuan/RavenMeZO/llama32_pair_20261129`. Code/environment: `/data/zhangyuxuan/RavenMeZO`.
