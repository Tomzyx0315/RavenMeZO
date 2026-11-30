# Loop count and optimization geometry — 2026-11-29

The same released `smcleish/Recurrent-Llama-3.2-train-recurrence-4` checkpoint is evaluated at 1, 2, 4, 8, and 16 loops. This varies executed depth, not the training recurrence or weights. Existing GSM8K generation evaluation continues independently.

- Fixed pinned checkpoint and tokenizer from `llama_pair/sources.json`.
- 32 training examples sampled without replacement with seed 20261129; full token sequences, prompt masked. Each loop count sees identical IDs, labels, initial-state seeds, and name-keyed parameter perturbations.
- One diagnostic objective: answer-token mean CE across all 32 examples. Microbatching does not define separate matrices. Two scopes: all parameters, then the shared adapter + recurrent blocks (prelude/coda frozen).
- FP32 model, TF32 off. FP64 CE, softmax and curvature reductions. Block activation recomputation preserves complete gradients through every loop.
- All perturbations restore exact CPU copies. No training updates or changed model checkpoints are saved.

## Quantities

The positive-semidefinite generalized Gauss–Newton matrix is `G = sum_t J_t.T (diag(p_t) - p_t p_t.T) J_t / N`, with N the answer-token count. This is not the empirical Fisher of per-example gradients, nor a certified neighborhood Hessian upper bound from the MeZO theorem.

Central differences of logits estimate Jv. An ordinary reverse pass at the original parameters computes `J.T C Jv`; no second-order autograd or explicit billion-dimensional matrix is needed.

For each scope:

1. Exact first-order gradient, loss, parameter count.
2. 32 common Gaussian probes for `tr(G)`, its sampling standard error, and signed Hessian directional finite differences. Default coordinate epsilon 1e-4.
3. First eight probes also use epsilon 3e-5 / 3e-4 / 1e-3, to check derivative and curvature sensitivity. Same directions across loop counts and scopes.
4. Eight disposable MeZO steps: epsilon 1e-3, hypothetical SGD learning rate 1e-5; record exact linear signal, actual loss change, symmetric curvature cost and Euclidean gradient error.
5. Power iteration for G: maximum 24 products, convergence requires relative residual < 0.02 and relative Rayleigh change < 0.001 after at least six products. Unit-vector radius 1e-4; first random vector uses coordinate-scale 1e-4 (radius sqrt(d)*1e-4) to avoid FP32 cancellation. Final direction checked at radii 0.00005 / 0.0001 / 0.0002. The R=16 acceptance found measurable nonlinear bias at radius 1e-3, so the concentrated-direction radius was reduced before formal runs.
6. Report `tr(G)/lambda_max(G)` with convergence and scale checks, plus absolute eigenvalue/trace. Compute gradient-direction GGN/Hessian curvature at gradient multipliers 1e-5, 3e-5 and 1e-4. The signed Hessian Q proxy is only emitted for positive gradient curvature.

Finite differences and finite power iteration are approximations. Inspect convergence/scale diagnostics before interpreting rank trends; if results are not stable, increase probes/iterations or adjust finite-difference radii. A fixed sample measures its own loss geometry, not a sample-size-independent population rank.

## Validation and execution

Seven tests compare all loop counts against the published forward and all gradients, verify GGN products/top eigenvalue against an explicit softmax linear-model matrix, verify microbatch invariance, and force an exception to verify exact restoration. A two-example R=16 actual-model acceptance precedes five formal jobs.

Code: `llama_pair/loop_geometry.py`; launch: `scripts/hd4_loop_geometry_one.sh GPU LOOPS LABEL [options]`. Each job runs in tmux on a separately checked idle GPU. Large inputs/results remain in `/data_fs/zhangyuxuan/RavenMeZO/studies/hd4_loop_geometry_20261129/`; code/environment remain under `/data/zhangyuxuan/RavenMeZO/`.

## Subsequent optimizer study

Do not launch new learning-rate sweeps as part of this diagnostic. The candidate ZO optimizers are plain SGD, SGD with momentum, and AdamW (initially weight decay 0). Each needs its own learning-rate grid. Keep one perturbation per global batch, paired data/seeds, and the same evaluation protocol. This will follow the loop-geometry results.
