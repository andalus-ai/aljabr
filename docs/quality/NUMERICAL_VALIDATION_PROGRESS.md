# Numerical Validation & Performance Progress

**Baseline release:** `0.2.0-alpha.1` (published & tagged on `andalus-ai/aljabr`)  
**Updated:** 2027-01-01

## Completed in this increment

1. **Expanded CI numerical gate** (`.github/workflows/numerical-validation.yml`):
   - Added `:plugins:ml:aljabr-signal:test`, `:plugins:ml:aljabr-classical-ml:test`, `:plugins:ml:aljabr-optim:test`, `:plugins:ml:aljabr-autograd:test`, and `:plugins:ml:aljabr-autograd-nn:test` to both the PR gate and the 3x weekly soak job.
2. **Autograd finite-difference verification**:
   - Added `DifferentiableLinearFiniteDifferenceTest` (`plugins/ml/aljabr-autograd-nn`) verifying directional derivatives of `input`, `weight`, and `bias` against central differences under nonlinear loss.
   - Expanded `AutogradFiniteDifferenceValidationTest` (`plugins/ml/aljabr-autograd`) with a composite check covering `matmul`, `transpose`, `addBias`, scalar `add`/`mul`/`div`, `sub`, fan-out reuse, and `mean`.
3. **Cross-backend numerical parity contract**:
   - Added `NumericalParityBackendContract` (`backend/testing/aljabr-backend-testkit`) checking `matmul`, `softmax` (stability + row sums), `silu`, `gelu`, `rmsNorm`, `layerNorm`, and `attention` (causal + non-causal) against an independent double-precision scalar reference.
   - Wired into `CpuNumericalParityContractTest` (`backend/cpu/aljabr-backend-cpu`) and `MetalNumericalParityContractTest` (`backend/metal/aljabr-backend-metal`).
   - **Bugs caught & fixed**:
     - `MetalComputeBackend.attention(Q, K, V, null, false)` previously forwarded `[B, H, S, D]` non-causal tensors to `MetalComputeBackend.attention(Q, K, V)`, which expects `[B, T, H, D]` and invokes causal `flashAttention`. Routed `attention(Q, K, V, additiveMask, causal)` to the explicit CPU fallback until native `[B, H, S, D]` support is implemented.
     - `MetalComputeBackend.softmax(a, dim)` previously checked `dim == rank - 1` without normalizing negative axes (`dim = -1`), causing silent CPU fallback. Normalized `dim` and tightened `MetalNumericalParityContractTest` to enable `aljabr.metal.enable_elementwise_kernels=true` and assert per-op `METAL_NATIVE` execution for `matmul`, `softmax`, `silu`, `gelu`, `rmsNorm`, and `layerNorm`.
4. **SVD `rank-deficient` optimization** (`SingularValueDecomposition.java`):
   - Profiled `factorWithDiagnostics` (`dim=256, tall, rank-deficient`) with `-prof gc`: **`1572.826 ms/op`** (`19` sweeps, `~82.8 ms/sweep`, `3.48 MB/op`, `gc.count ≈ 0`), confirming the ~2× cost/sweep came from CPU work rather than GC.
   - Updated `completeOrthonormalColumn` to pick the canonical basis direction with minimum squared projection onto existing orthonormal columns first (avoiding repeated rejected MGS passes).
   - Re-measured under the identical `-prof gc` JMH command: **`707.661 ms/op`** (`19` sweeps, **`~37.2 ms/sweep`**, `3.48 MB/op`, **2.22× faster / −55% latency**), matching `graded` (`35.9 ms/sweep`) and `ill-conditioned` (`37.3 ms/sweep`) with unchanged accuracy (`finalMaxCorrelation ≈ 1e-10`) and `:plugins:ml:aljabr-linear-algebra:test` green.
5. **Metal elementwise honest fallback reporting** (`MetalComputeBackend.java`):
   - Preserved the C-level CPU fallback contract in `aljabr_metal_elementwise.m` (tested by `MetalBindingNativeFallbackTest.nativeElementwiseStillWorksWhenRuntimeCpuFallbackIsActive`) and gated `silu`, `gelu`, `softmax`, `layerNorm`, and `rmsNorm` in `MetalComputeBackend` on `metalBinding.nativeElementwiseKernelsAvailable()` so C-level CPU fallbacks are never reported as `METAL_NATIVE`. Rebuilt `libaljabr_metal.dylib`.
6. **Reproducible JMH baseline & provenance pipeline**:
   - Added/hardened `scripts/perf/check-jmh-regression.py`, `scripts/perf/capture-jmh-metadata.py`, `scripts/perf/run-jmh-baseline.sh`, and `scripts/perf/validate-jmh-baseline-registry.py` (33/33 Python unit tests passing).
   - Cleaned up duplicated/mangled content in `docs/performance/JMH_BASELINE_PROVENANCE.md`.
   - Wired optional provenance sidecar capture (`DEVICE=...`) into `scripts/perf/profile-svd.sh`.

## Remaining gates for `beta` / `1.0.0`

- [ ] Evaluate sweep reduction for `SVD` `graded` (28 sweeps) and `ill-conditioned` (37 sweeps) without degrading `finalMaxCorrelation` (~1e-10).
- [x] Register clean two-fork Apple M4 SVD baselines for all four `tall-256` spectra in `benchmarks/baselines/registry.json`:
  - `svd-apple-m4-cpu-tall-256-random-f2`: `463.732 ± 12.125 ms/op` (clean `923d09c5f`)
  - `svd-apple-m4-cpu-tall-256-rank-deficient-f2`: `700.748 ± 7.581 ms/op` (clean `923d09c5f`)
  - `svd-apple-m4-cpu-tall-256-graded-f2`: `1007.381 ± 32.170 ms/op` (clean `4d8778a00`)
  - `svd-apple-m4-cpu-tall-256-ill-conditioned-f2`: `1414.124 ± 146.657 ms/op` (clean `4d8778a00`)
- [x] Wire `capture-jmh-metadata.py` and `check-jmh-regression.py --require-provenance` into `real-schur-baseline-comparison.yml` and `svd-jmh-profile-matrix.yml` (plus absolute `OUT_DIR` resolution in `profile-svd.sh`).
- [x] Register clean two-fork Apple M4 CPU FlashAttention rank-2 baseline (`-prof gc`):
  - `cpu-flash-attention-r2-apple-m4-s512-d64-t4`: `444.261 ± 20.814 ops/s`, `gc.alloc.rate.norm = 147008.419 ± 5.484 B/op` (`62.278 MB/s`, `109` GC counts / `31 ms`, clean `aa19cb94c`).
- [ ] Add `wide` / `square` SVD baselines and rank-4 / KV-cache CPU attention `-prof gc` baselines.
- [ ] Run quantized Metal `Q4_K`/`Q6_K` batch parity tests (`1, 4, 8, 15, 16, 27`) on Apple Silicon with real model weights and document/resolve the B4 batch > 15 path (`MetalQ4KProductionDispatchCorrectnessTest` synthetic suite passed on Apple M4).
- [ ] Publish `0.2.0-alpha.1` (or `v*` release tag) to `andalus-ai` GitHub Packages to unblock `Audit published public API compatibility` in `Aljabr CI`.
- [ ] Run the full 3x `--rerun-tasks` numerical soak and Metal CI on release candidate tags.
