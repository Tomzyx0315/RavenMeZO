# Progress — 2026-11-29 23:50 +08:00

All five main conditions have completed both parameter scopes and passed numerical, power-convergence and trace-precision checks.

| Loops | All-parameter GGN rank | Shared-loop GGN rank | All-parameter rank excluding sample index 21 |
|---:|---:|---:|---:|
| 1 | 61.40 | 89.48 | not scheduled |
| 2 | 58.42 | 69.61 | not scheduled |
| 4 | 28.72 | 28.76 | 41.67 [41.16, 42.18] |
| 8 | 3.05 | 2.96 | 19.54 [19.28, 19.79] |
| 16 | 2.37 | 2.30 | running |

Brackets are conditional 95% trace Monte Carlo intervals, not data-population intervals. All completed results passed checks. R=4 and R=8 leave-one-out runs both finished with 64 probes. The decrease from R=4 to R=8 remains in the paired 31-example sample, but is substantially less severe than the original 32-example decrease. This supports strong sample sensitivity of the leading curvature direction.

R=16 leave-one-out is still in power iteration. Its main shared-parameter result is now final: 2.3012, interval [2.2705, 2.3319].

The [Llama pair learning-rate/optimizer queue](../llama_pair_sweep_20261129/README.md) is active and waits for this remaining diagnostic and the original recurrent MeZO evaluation. Existing runs were not interrupted.

Raw state: `snapshot_2350.json`.
