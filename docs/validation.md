# Validation — 2026-11-24

Historical initial CPU validation. Full-size GPU acceptance and training have since completed. Current pair validation is recorded in the [sweep protocol](llama_pair_sweep.md#actual-model-validation), and exact-curvature checks in the [geometry protocol](hd4_loop_geometry_exact.md). The remaining-work paragraph below refers only to the original setup date.

Final result: **26 passed**, Python 3.12.14 / PyTorch 2.6.0 / Transformers 4.51.0,
including four two-process CPU distributed checks. No full-size model weights were loaded.

GSM8K preparation also completed against the actual released tokenizer: 6,961 train,
512 dev, 1,319 test; zero overlength examples and zero empty training targets.
The longest training input is 585 tokens. See `gsm8k_manifest.json` for pinned sources.

CPU tests use reduced-width models instantiated from the **vendored Raven implementation**,
with GQA, prelude injection, random initial states, and four shared-core applications.
They do not substitute a linear toy recurrence for the Transformer.

Validated locally:

- Full and truncated outputs and all parameter gradients agree with upstream schedules `(0,4)` and `(3,1)`.
- Full shared gradient equals the first-three-loop contribution plus the last-loop contribution.
- Hybrid's directional derivative agrees with the exact first-three-loop VJP.
- One global direction and token-weighted objective are preserved across microbatch accumulation.
- Two CPU ranks reproduce the single-process global-batch loss/estimator/gradients for all four modes.
- `lambda=0` exactly matches truncated; norm matching is applied after accumulation.
- Parameter probes restore weights within FP32 rounding error, including exceptions.
- Seed-replayed MeZO updates agree with an explicitly constructed SGD update; MeZO leaves no `.grad` tensors.
- Per-example random states and valid-token outputs are invariant to right padding/microbatch grouping.
- Cached greedy decoding matches uncached decoding on the same initialized model and state noise.
- All four training entry paths save and resume to bit-identical CPU parameters at the same final step.
- Target labels shift once; prompt tokens are masked; data order resumes deterministically.

The CPU distributed tests require permission for local process communication.
The comparison's reference precision is FP32; mixed-precision finite-difference behavior is not claimed.

Remaining experimental validation: load the full released weights on a GPU, check initial GSM8K
metrics, measure memory/time, then choose learning rates before a substantive comparison.
No remote training was launched during this setup.
