# Progress — 2026-11-29 23:23 +08:00

Snapshot captured: 2026-11-29T23:23:19.901958+08:00.

All five all-parameter measurements passed the configured numerical/convergence checks. R=1/2/4/8 also completed the shared-parameter scope; R=16 shared scope and all three leave-one-out comparisons remain in progress. No new errors were observed.

| Loops | All-parameter GGN rank | Trace-MC 95% interval | Shared-loop GGN rank | All-parameter trace | All-parameter top eigenvalue |
|---:|---:|---:|---:|---:|---:|
| 1 | 61.405 | [60.836, 61.974] | 89.479 | 44679.7 | 727.6 |
| 2 | 58.416 | [57.811, 59.022] | 69.605 | 43022.6 | 736.5 |
| 4 | 28.720 | [28.372, 29.069] | 28.762 | 45357.7 | 1579.3 |
| 8 | 3.047 | [3.014, 3.079] | 2.959 | 68626.7 | 22524.3 |
| 16 | 2.366 | [2.340, 2.392] | running | 80405.5 | 33980.8 |

Intervals include trace Monte Carlo uncertainty conditional on the fixed 32 examples and estimated top eigenvalue. They do not quantify population/sample-selection uncertainty. All completed scopes used 64 projected probes and passed two independent power starts.

## Sample sensitivity

Original sample index 21 (row ID 4653) contributes 49.80%, 96.07%, and 98.62% of the all-parameter leading-direction GGN quadratic at R=4/8/16. Its shares of total trace are smaller: at R=8 it accounts for 33.87%, and at R=16 for 43.68%. Thus the sharp rank decrease is associated with a strongly sample-concentrated leading eigenvalue.

The separately labelled 31-example sensitivity runs retain the same other examples and renormalize by remaining answer tokens. Both power starts have converged:

| Loops | Full sample top eigenvalue | Leave-index-21-out top eigenvalue | Status at snapshot |
|---:|---:|---:|---|
| 4 | 1579.28 | 1061.16 | Trace 23/64 |
| 8 | 22524.27 | 2421.08 | Trace about to start |
| 16 | 33980.79 | pending | Queued after main shared scope |

Do not treat the partial leave-one-out traces as finalized rank measurements. R=16 main shared scope is at trace 23/64; its two power starts agree near 20888.45.

## GSM8K evaluation update

Recurrent full FO generation evaluation completed on all 512 dev examples at 1024-token budget: initial 218/512 (42.58%); epoch 1 252/512 (49.22%); epoch 2 253/512 (49.41%); epoch 3 262/512 (51.17%). Recurrent MeZO final generation evaluation is still running (352/512 in the separate live check); no partial accuracy is used for comparison.

Raw numerical state: `snapshot_2323.json`. Generation records: `gsm8k_progress_2325.json`.
