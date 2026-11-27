# Raven-TinyLlama / GSM8K startup checks

Formal training subsequently completed for all four arms. See [final results and gradient statistics](formal/README.md).

The pinned weights downloaded and passed SHA-256 verification on 2026-11-25 at 00:29
China time. The tmux tasks continued while the local connection was unavailable.
All four single-GPU real-weight checks passed by 00:32, using physical GPU 7.

Three optimizer steps, global batch 16, FP32, the original 1,306-step learning-rate
schedule and warmup. Validation here uses only the first **8 dev examples**; it is
a numerical check, not the formal experiment. Initial loss is 1.233431717 for every arm.

| Mode | Loss after 3 steps | Peak allocated GiB | Median seconds/update |
|---|---:|---:|---:|
| Full gradient | 1.233285574 | 11.952 | 1.886 |
| Truncated | 1.233332583 | 8.796 | 1.149 |
| MeZO | 1.233088434 | 3.641 | 1.826 |
| Local ZO + FO | 1.233326483 | 8.807 | 2.097 |

Peak memory includes a separate check of the longest training sequence (585 tokens).
Timing excludes validation/checkpointing. CUDA context/reserved memory is not included
in the allocated-memory column. All cached/uncached greedy decoding checks passed.

Raw ZO gradients remain large: MeZO norms span 112,216–508,284 and hybrid norms
197–19,872, versus approximately 10–12 for full FO. These raw-ZO arms use lambda 1,
without norm matching. Three warmup updates do not establish longer-run stability.

At 10:34 formal training had not started: the original queue unnecessarily waited for
all eight GPUs. The queue was corrected to allocate any available pair after two idle
checks, keeping two ranks and every training hyperparameter unchanged. GPUs reserved by
an active run cannot be reused during its acceptance-to-training process transition.
Four scheduling tests passed both locally and on hd-1. Actual launch/update status is
recorded separately in the server's `setup/train_events.jsonl` and each run's metrics.

At **10:39:31**, the corrected queue allocated GPUs **0,4** to Full FO. Its two-rank/NCCL
acceptance passed, including cached/uncached decoding. At **10:41:38**, the formal run
had loaded the released checkpoint and was performing initial validation (no optimizer
updates yet); target 1,306 steps. Truncated, MeZO and Hybrid remained queued for an idle
pair. See `status_20261125_started.json` for the exact configuration and snapshot.
