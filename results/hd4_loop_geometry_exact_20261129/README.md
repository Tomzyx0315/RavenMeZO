# Exact loop geometry — hd-4, 2026-11-29

Final status, 2026-11-30: all ten main measurements (five loop counts × two parameter scopes) and all three paired leave-one-out measurements completed and passed their checks. The subsequent [Llama pair optimizer sweep](../llama_pair_sweep_20261129/README.md) is also complete. Earlier `PROGRESS_*.md` files are historical snapshots.

## Final results

| Loops | All-parameter GGN rank | Shared adapter/core rank | All parameters, omit original index 21 |
|---:|---:|---:|---:|
| 1 | 61.40 | 89.48 | not measured |
| 2 | 58.42 | 69.61 | not measured |
| 4 | 28.72 | 28.76 | 41.67 |
| 8 | 3.05 | 2.96 | 19.54 |
| 16 | 2.37 | 2.30 | 24.37 |

All parameters: 1,385,228,288; shared adapter/core: 373,317,632. All runs use the same released recurrent checkpoint, not independently trained models at each depth. The original very low ranks at 8/16 loops depend strongly on one example. Omitting that same example gives a non-monotonic 4/8/16-loop trend. The paired omission is a sensitivity check, not a replacement for the primary results.

## High-curvature example

Original diagnostic index **21 (zero-based)** is training row **ID 4653**, selected with sample seed 20261129; state seed is 23817. Source: `llama32_pair_20261129/data/gsm8k/train.jsonl` under the shared storage root.

> A local school is holding a food drive. Mark brings in 4 times as many cans as Jaydon. Jaydon brings in 5 more than twice the amount of cans that Rachel brought in. If there are 135 cans total, how many cans did Mark bring in?

The supplied solution sets Rachel = x, Jaydon = 2x+5, Mark = 8x+20, so 11x+25=135 and Mark=100. The final answer is correct. The answer uses compact algebra and includes `x=<<10=10>>10`; no causal role for this formatting has been established.

It has 155 input tokens and 85 supervised answer tokens, only 2.67% of the diagnostic batch's 3,188 answer tokens. It is not an unusually long example within this batch.

| Loops | Share of leading-direction curvature | Estimated share of total trace |
|---:|---:|---:|
| 1 | 1.88% | 3.91% |
| 2 | 2.35% | 3.73% |
| 4 | 49.80% | 5.24% |
| 8 | 96.07% | 33.87% |
| 16 | 98.62% | 43.68% |

These shares come from `all_summary.json` fields `top_direction_example_contributions` and `trace_example_estimates`, each divided by its sum. They measure different quantities: 98.62% of the top-direction quadratic is not 98.62% of total curvature. High GGN curvature also does not establish high loss or an incorrect generated answer. Token/layer localization and sensitivity to alternative s0 seeds remain open.

Raw summaries and original sample IDs are archived in `snapshot_20261130_0939.json`, under `studies.hd4_loop_geometry_exact_20261129`. Configurations and the [measurement protocol](../../docs/hd4_loop_geometry_exact.md) specify the derivative and sampling checks. Code: `llama_pair/loop_geometry_exact.py`; launcher: `scripts/hd4_loop_geometry_exact_one.sh`.

## Changes from the finite-difference measurement

- Use forward AD for Jv and reverse AD for JᵀCJv. Trace and eigenvalue estimates no longer depend on a finite-difference step. Finite differences remain diagnostic comparisons only.
- Keep the same checkpoint, 32 training examples, state seeds and 1/2/4/8/16 executed loops. Measure all parameters and shared loop/adapter parameters.
- Two independent power starts; residual, eigenvalue change and restart agreement gates. Up to 64 iterations per start.
- Exact contribution from the leading direction plus a projected Gaussian trace estimate. At least 64 probes; extend to 256 if needed to reach 2.5% relative standard error. Report the conditional Monte Carlo interval and all numerical checks.
- Save per-example curvature contributions. R=4/8/16 main jobs are each followed by a separately labelled all-parameter 31-example sensitivity run, omitting original sample index 21. All primary runs retain all 32 examples.

## Validation

The 16 relevant unit tests passed. Actual-model R=16 acceptance covered all 32 diagnostic examples (3,188 answer tokens):

| Check | Result |
|---|---:|
| Forward/reverse directional relative RMS error | 1.4771e-5 (0.001477%) |
| Maximum JVP/VJP quadratic relative discrepancy | 2.2871e-6 (0.000229%) |
| Maximum primal logit discrepancy | 0 |
| Peak allocated GPU memory | 12.5164 GiB |
| Bitwise parameter restoration | passed |
| Initial/final loss | 1.4744242282468736 |

The acceptance used only two power products and two trace probes: its stored rank and interval are **not converged results**. `checks_passed=false` in its measurement summary is expected; the separate numerical/memory acceptance gate passed.

The acceptance direction attributed 98.8% of its quadratic to original index 21, motivating the paired leave-one-out measurements. Final converged contributions are reported above.

## Historical launch allocation

| Loops | GPU | tmux session | Follow-up after both scopes |
|---:|---:|---|---|
| 1 | 0 | raven-geometry-exact-r1 | — |
| 2 | 2 | raven-geometry-exact-r2 | — |
| 4 | 4 | raven-geometry-exact-r4 | all parameters, omit sample index 21 |
| 8 | 5 | raven-geometry-exact-r8 | all parameters, omit sample index 21 |
| 16 | 7 | raven-geometry-exact-r16 | all parameters, omit sample index 21 |

Large outputs/eigenvectors: `/data_fs/zhangyuxuan/RavenMeZO/studies/hd4_loop_geometry_exact_20261129/`. Existing code/environment: `/data/zhangyuxuan/RavenMeZO/`. These geometry runs made no saved training updates. Generation evaluation and the subsequent learning-rate sweep have since completed.

The old finite-difference runs at R=1/2/4/8 finished; R=16 was stopped after its all-parameter stage and partial shared-parameter stage because its consistency checks were inadequate. All old data and the stop reason were retained. `snapshot_before_formal.json` preserves that state.

Reported effective rank is the pointwise **GGN proxy** `tr(G)/lambda_max(G)`. Monte Carlo intervals condition on the fixed sample and estimated eigenvalue; they are not population intervals or the MeZO theorem's neighborhood bound.
