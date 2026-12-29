# Numerical Validation & Performance Progress

**Baseline release:** `0.2.0-alpha.1` (published & tagged on `andalus-ai/aljabr`)  
**Updated:** 2026-12-29

## Completed in this increment

1. **Expanded CI numerical gate** (`.github/workflows/numerical-validation.yml`):
   - Added `:plugins:ml:aljabr-signal:test`, `:plugins:ml:aljabr-classical-ml:test`, `:plugins:ml:aljabr-optim:test`, `:plugins:ml:aljabr-autograd:test`, and `:plugins:ml:aljabr-autograd-nn:test` to both the PR gate and the 3x weekly soak job.
2. **Autograd NN finite-difference verification**:
   - Added `DifferentiableLinearFiniteDifferenceTest` (`plugins/ml/aljabr-autograd-nn`) verifying directional derivatives of `input`, `weight`, and `bias` against central differences under nonlinear loss.
3. **Cross-backend numerical parity contract**:
   - Added `NumericalParityBackendContract` (`backend/testing/aljabr-backend-testkit`) checking `matmul`, `softmax` (stability + row sums), `silu`, `gelu`, `rmsNorm`, `layerNorm`, and `attention` (causal + non-causal) against an independent double-precision scalar reference.
   - Wired into `CpuNumericalParityContractTest` (`backend/cpu/aljabr-backend-cpu`) and `MetalNumericalParityContractTest` (`backend/metal/aljabr-backend-metal`, verifying `METAL_NATIVE` execution when Metal is active).
   - **Bug caught & fixed**: `MetalComputeBackend.attention(Q, K, V, null, false)` previously forwarded `[B, H, S, D]` non-causal tensors to `MetalComputeBackend.attention(Q, K, V)`, which expects `[B, T, H, D]` and invokes causal `flashAttention`. Routed `attention(Q, K, V, additiveMask, causal)` to the explicit CPU fallback until native `[B, H, S, D]` support is implemented.
4. **Automated JMH regression checker**:
   - Added `scripts/perf/check-jmh-regression.py` to compare baseline and current JMH JSON reports (`thrpt` and latency modes) with a configurable `--max-regression` threshold.

## Remaining gates for `beta` / `1.0.0`

- [ ] Wire `scripts/perf/check-jmh-regression.py` into `real-schur-baseline-comparison.yml` and `svd-jmh-profile-matrix.yml` (and add a scheduled/manual CPU attention JMH baseline check with `-Pjmh.prof=gc`).
- [ ] Run quantized Metal `Q4_K`/`Q6_K` batch parity tests (`1, 4, 8, 15, 16, 27`) on Apple Silicon hardware and resolve/document the B4 batch > 15 path.
- [ ] Add finite-difference checks for any remaining `NNModule` differentiable adapters beyond `DifferentiableLinear`.
- [ ] Run the full 3x `--rerun-tasks` numerical soak and Metal CI on release candidate tags.
