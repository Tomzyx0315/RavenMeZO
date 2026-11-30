# Loop-count geometry diagnostic — hd-4, 2026-11-29

> Superseded for rank inference by the [automatic-differentiation measurement](../../docs/hd4_loop_geometry_exact.md). The full 32-example R=16 sample showed substantial finite-difference JVP/VJP disagreement despite the earlier two-example acceptance. These original measurements are retained; a converged finite-difference iteration alone does not validate its rank.

Status: formal runs launched at approximately 21:49 +08:00. Results are still in progress; `status.json` is a captured snapshot.

The released Recurrent-Llama-3.2 train-recurrence-4 checkpoint is held fixed. Execute 1 / 2 / 4 / 8 / 16 loops on GPUs 0 / 2 / 4 / 5 / 7. Existing generation evaluations continue on GPUs 1 / 3 / 6.

Each condition uses identical 32 training examples and initial-state seeds, and measures both all 1,385,228,288 parameters and the 373,317,632 shared loop/adapter parameters. Measure GGN trace/top eigenvalue/effective rank, true-gradient directional curvature, finite-difference scale sensitivity, and disposable ZO update loss changes. No modified weights are saved.

See [measurement protocol](../../docs/hd4_loop_geometry.md). Code is in `llama_pair/loop_geometry.py`, launched with `scripts/hd4_loop_geometry_one.sh`. Each formal run has its own tmux session `raven-loop-geometry-r{R}`.

Seven mathematical/forward/gradient/restoration tests passed. R=16 actual-model acceptance used 12.14 GiB peak allocated memory and restored parameters bitwise. Precision checks motivated different step sizes for random Gaussian directions and concentrated power-iteration directions: coordinate epsilon 1e-4 for trace probes; unit-vector radius 1e-4 after the first power step. Final acceptance JVP/VJP quadratic agreement was within 0.47%, and the three-radius GGN spread was 2.96%.

`acceptance_r16*` are two-example validation runs with only 1–2 random probes and 2–3 power iterations. Their rank values are not the formal loop-count comparison. The earlier radius trials are retained to document the precision calibration. `setup/` records tests, code hashes, the plan, launch commands, and acceptance gate.

Server outputs: `/data_fs/zhangyuxuan/RavenMeZO/studies/hd4_loop_geometry_20261129/`. Code/environment: `/data/zhangyuxuan/RavenMeZO/`. Subsequent optimizer/learning-rate sweeps have not been launched.
