# Exact loop-geometry measurement — 2026-11-29

Completed: all ten main scope/loop measurements and three leave-one-out measurements passed their checks. [Final results and sample audit](../results/hd4_loop_geometry_exact_20261129/README.md). Execution notes below describe the original launch; the subsequent learning-rate sweep has also completed.

This replaces the finite-difference GGN measurements as the main effective-rank estimator. The original data remain in `hd4_loop_geometry_20261129` for comparison. The first pass showed substantial step-size dependence at 8 and 16 loops; convergence of a finite-difference power iteration alone did not establish an accurate eigenvalue.

## Fixed objective

Use the same pinned recurrent Llama checkpoint at 1, 2, 4, 8, and 16 loops, the same 32 sampled GSM8K training examples, the same answer-token mean CE and initial-state seeds. Measure both all parameters and shared adapter/core parameters. There are no saved training updates. We measure the pointwise generalized Gauss–Newton matrix

`G = sum_t J_t.T (diag(p_t) - p_t p_t.T) J_t / N`,

and report `r_G = tr(G) / lambda_max(G)`. This is a PSD curvature proxy, not the neighborhood Hessian upper bound used in the MeZO theorem. The full Hessian can be indefinite and is not silently substituted by G.

## Derivative accuracy

`llama_pair.loop_geometry_exact.py` computes `Jv` with forward-mode automatic differentiation and `J.T C Jv` with reverse-mode differentiation. No finite-difference step enters trace or eigenvalue estimation. All stages use PyTorch math SDPA because fused attention does not support the required forward AD in this environment. Parameters/tangents are FP32, TF32 is off, CE/softmax/scalar reductions are FP64. Reverse passes retain block activation recomputation.

Forward AD runs without a reverse graph, then releases its GPU parameter tangents before the reverse pass. Original weights and vector storage are on CPU. Model weights must be bitwise restored, and the final loss must match the initial loss.

Audits check:

- Primal logits match the baseline (maximum absolute error <= 1e-4).
- Forward directional derivative agrees with the exact reverse gradient dot product (relative RMS error <= 1e-3, both initial audit and trace probes).
- Each power step satisfies `v.T Gv = (Jv).T C Jv` within 1e-3 relative error.
- Finite differences at 1e-6, 3e-6, 1e-5, 3e-5, 1e-4 and 1e-3 are recorded on four common directions for comparison only.

## Spectral and sampling precision

Run two independently initialized power iterations, each up to 64 products. Require at least six iterations, relative residual < 0.005 and relative Rayleigh change < 1e-4. Both starts must converge and agree within 1%. These checks support a top-eigenvalue estimate; they do not constitute a rigorous global eigenvalue upper bound.

For any independently chosen unit vector u,

`tr(G) = u.T G u + E[(Pz).T G(Pz)]`, with `P=I-u u.T`, `z ~ N(0,I)`.

Use the best power direction as u. Its large contribution is evaluated directly, reducing stochastic trace variance. This identity remains correct if u is only approximately an eigenvector. Power starts and trace probes use distinct seeds. Trace probes retain the same name-keyed random streams across loop counts/scopes.

Use at least 64 probes, extending in blocks of 16 up to 256 until relative Monte Carlo standard error <= 2.5%. Report trace, standard error, normal-approximation 95% interval, eigenvalue, residuals, restart agreement, and rank. The rank interval propagates trace sampling error conditional on the estimated eigenvalue and this fixed dataset. It is not a data-population interval and does not cover floating-point, finite-iteration or sequential-stopping error. Failed checks remain explicit; no validated rank is claimed for them.

Per-example contributions to each curvature quadratic are saved, allowing checks of whether a single example drives a spectral trend. The gradient-direction GGN Rayleigh quotient and `2 + tr(G)/kappa_g` are reported as GGN proxies, not actual-Hessian optimizer guarantees.

## Execution and records

- Code/environment: `/data/zhangyuxuan/RavenMeZO` (existing environment reused).
- Results, logs and optional final eigenvectors: `/data_fs/zhangyuxuan/RavenMeZO/studies/hd4_loop_geometry_exact_20261129`.
- Launch: `bash scripts/hd4_loop_geometry_exact_one.sh GPU LOOPS LABEL [options]` in tmux on checked idle GPUs.
- Full-32-example R=16 acceptance precedes formal runs. Acceptance uses fewer power/trace iterations to test numerical identities and memory, not to claim a converged rank.
- Existing GSM8K generation evaluation continues. No learning-rate or optimizer sweep is launched here.

Nine unit tests passed before real-model acceptance: explicit-matrix GGN/eigenvalue, R=1/4/16 forward/reverse identities and symmetry for both scopes, full-basis deflated-trace identity, microbatch invariance and restoration after exceptions.

## Sample sensitivity follow-up

The full-32 R=16 acceptance found large directional curvature contributions from original sample index 21 (0-based). After each main R=4/8/16 job, repeat the all-parameter measurement on the same original sample with only index 21 omitted. The objective is renormalized by the remaining answer-token count. These paired 31-example runs are a sensitivity check; they do not replace or filter the primary 32-example results. Use the same omission across all three loop counts and report both. Other sample seeds can be selected explicitly through `--sample-seed`; the primary seed remains 20261129.
