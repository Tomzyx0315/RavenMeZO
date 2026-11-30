# Progress — 2026-11-29 22:05 +08:00

Five formal runs are active without reported errors. Full-parameter trace probing is mostly complete; top-eigenvalue power iterations have just started. Shared-loop-only probing has not started. Effective-rank estimates are not yet available.

Same 32 training examples, same seeds. The direction-error columns compare finite-difference directional derivatives with exact FO directional derivatives across the same first eight Gaussian directions. Relative RMSE is sqrt(sum(error^2)/sum(exact^2)).

| Loops | Loss | Gradient norm | FD relative RMSE, epsilon 3e-5 | FD relative RMSE, epsilon 1e-3 |
|---|---:|---:|---:|---:|
| 1 | 1.5561 | 11.75 | 0.026% | 7.97% |
| 2 | 1.4997 | 11.60 | 0.022% | 6.92% |
| 4 | 1.4740 | 12.23 | 0.017% | 6.25% |
| 8 | 1.4732 | 12.88 | 0.680% | 9.05% |
| 16 | 1.4744 | 13.73 | 13.014% | 20.90% |

Loss saturates at about four loops, while local sensitivity continues changing. R=16 shows strong finite-difference scale dependence on this larger sample. Its current trace/power estimates must not be interpreted as an accurate infinitesimal GGN rank without finer-scale validation. The two-example acceptance did not cover this sample-dependent sensitivity.

The raw snapshot and summary retain preliminary trace values computed on 20 common directions; these are finite-step measurements, not final validated rank estimates. All eight disposable ZO updates reduced the same diagnostic-batch loss in each loop condition; this is not a held-out accuracy or long-run training result.

The recurrent Llama initial GSM8K evaluation completed: 218/512 = 42.58% at the 1,024-token budget. Epoch-1 full-FO evaluation has started. Recurrent MeZO epoch-3 evaluation is still partial (156/512 at the first status read).
