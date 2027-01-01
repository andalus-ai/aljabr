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
7. **SVD column-major storage & per-sweep descending-norm sorting** (`SingularValueDecomposition.java`):
   - Stored working columns contiguously (`bCols[col][row]`, `vCols[col][row]`) and sorted column references by descending squared norm at the start of each Jacobi sweep (de Rijk-style ordering; zero-copy pointer swaps, overflow-safe because `bCols` is normalized by `inputScale`).
   - Verified `:plugins:ml:aljabr-linear-algebra:test` green (`SingularValueDecompositionTest` + `SingularValueDecompositionExtremeScaleTest`) and re-benchmarked all four `tall-256` spectra with JMH `factorWithDiagnostics` (`-f 1 -wi 3 -i 5 -w 1s -r 1s` on Apple M4 / GraalVM 25):
     - `random`: `463.732 → 185.404 ms/op` (**2.50× faster, −60.0%**), sweeps `11 → 9`
     - `rank-deficient`: `700.748 → 291.244 ms/op` (**2.41× faster, −58.4%**), sweeps `19 → 14`
     - `graded`: `1007.381 → 315.540 ms/op` (**3.19× faster, −68.7%**), sweeps `28 → 17`
     - `ill-conditioned`: `1414.124 → 384.941 ms/op` (**3.67× faster, −72.8%**), sweeps `37 → 20`

## Remaining gates for `beta` / `1.0.0`

- [x] Evaluate and apply sweep reduction + contiguous column layout for `SVD` `graded` (`28 → 17` sweeps) and `ill-conditioned` (`37 → 20` sweeps) while preserving convergence tolerance.
- [x] Register clean two-fork Apple M4 SVD baselines for all four `tall-256` spectra in `benchmarks/baselines/registry.json`:
  - `svd-apple-m4-cpu-tall-256-random-f2`: `463.732 ± 12.125 ms/op` (clean `923d09c5f`)
  - `svd-apple-m4-cpu-tall-256-rank-deficient-f2`: `700.748 ± 7.581 ms/op` (clean `923d09c5f`)
  - `svd-apple-m4-cpu-tall-256-graded-f2`: `1007.381 ± 32.170 ms/op` (clean `4d8778a00`)
  - `svd-apple-m4-cpu-tall-256-ill-conditioned-f2`: `1414.124 ± 146.657 ms/op` (clean `4d8778a00`)
- [x] Wire `capture-jmh-metadata.py` and `check-jmh-regression.py --require-provenance` into `real-schur-baseline-comparison.yml` and `svd-jmh-profile-matrix.yml` (plus absolute `OUT_DIR` resolution in `profile-svd.sh`).
- [x] Register clean two-fork Apple M4 CPU FlashAttention rank-2 baseline (`-prof gc`):
  - `cpu-flash-attention-r2-apple-m4-s512-d64-t4`: `444.261 ± 20.814 ops/s`, `gc.alloc.rate.norm = 147008.419 ± 5.484 B/op` (`62.278 MB/s`, `109` GC counts / `31 ms`, clean `aa19cb94c`).
- [x] Register clean two-fork Apple M4 CPU SVD v2 baselines (`c0795e0b6`, col-major + norm-sort, including `wide` and `square`):
  - `svd-apple-m4-cpu-tall-256-random-v2`: `180.235 ± 3.144 ms/op` (`9.0` sweeps, **2.57× faster**)
  - `svd-apple-m4-cpu-tall-256-rank-deficient-v2`: `291.623 ± 3.441 ms/op` (`14.0` sweeps, **2.40× faster**)
  - `svd-apple-m4-cpu-tall-256-graded-v2`: `318.851 ± 6.695 ms/op` (`17.0` sweeps, **3.16× faster**)
  - `svd-apple-m4-cpu-tall-256-ill-conditioned-v2`: `382.379 ± 4.785 ms/op` (`20.0` sweeps, **3.70× faster**)
  - `svd-apple-m4-cpu-wide-256-random-v2`: `181.987 ± 4.239 ms/op` (`9.0` sweeps)
  - `svd-apple-m4-cpu-square-256-random-v2`: `98.437 ± 1.716 ms/op` (`9.0` sweeps)
- [x] Add rank-4 / KV-cache CPU attention `-prof gc` baselines (clean `b5c6b1bf6`):
  - `cpu-attention-r4-sdpa-apple-m4-h8-s256-d64`: `76.225 ± 12.205 ops/s`, `5,661 B/op` (`0.4 MB/s`, `0` GC)
  - `cpu-attention-r4-causal-apple-m4-h8-s256-d64`: `162.481 ± 8.052 ops/s`, `5,610 B/op` (`0.9 MB/s`, `0` GC)
  - `cpu-kvcache-attn-apple-m4-s512-d64-heap`: `7,558.014 ± 401.708 ops/s`, `2.10 MB/op` (`15.1 GB/s` alloc rate, `608` GC / `257 ms`)
  - `cpu-kvcache-attn-apple-m4-s512-d64-block-compressed`: `41.113 ± 0.590 ops/s`, `16.62 MB/op` (`651.5 MB/s`, `44` GC / `14 ms`)
- [x] Reduce per-query allocation in `CpuKVCacheStreamingAttention`:
  - [x] `HeapKVCacheStorage` implements `KVCacheAttentionBlockReader` (zero-copy `readAttentionBlocks`, Apple M4 `S=512, D=64`): **`7,558 → 20,063 ops/s` (2.65× faster)**, **`2,097,985 → 846 B/op` (2,480× less alloc)**, **`15.1 GB/s → 16.2 MB/s`**, GC counts **`608 → ≈ 0`** (registered as `cpu-kvcache-attn-apple-m4-s512-d64-heap-v2`, clean `6cb7c72e0`).
  - [x] `BlockCompressedKVCacheStorage` scratch buffer reuse + `TurboQuantQjlTransform.reconstruct` row-major zero-temp loop + `TurboQuantProdKVCacheCodec.decode` inline padding validation (Apple M4 `S=512, D=64`): **`41.113 → 89.664 ops/s` (2.18× faster)**, **`16.62 → 12.10 MB/op` (−27.2%)** (registered as `cpu-kvcache-attn-apple-m4-s512-d64-block-compressed-v2`, clean `dc251195b`).
- [x] Consolidate duplicate numerical helpers onto zero-dependency `:plugins:ml:aljabr-numerics` (`18` total JMH baselines registered in `benchmarks/baselines/registry.json`):
  - `a726f4504`: Extended `CompensatedSum` with `NonFinitePolicy` (`REJECT` default, `ALLOW` for IEEE-754 propagation), deleted duplicate `aljabr-dataframe/CompensatedSum.java`, and wired `GroupedDataFrame` and `SeriesStatistics` to reuse `aljabr-numerics`.
  - `de7dc5720`: Replaced 4 duplicate `logGamma`/`erf` implementations (`TurboQuantScalarCodebook`, `Qwen3AsrAudioEncoderLayer`, `Qwen3AsrAudioEncoderOutputHead`, `WhisperEncoderCpuKernels`) with `SpecialFunctions.logGamma` / `SpecialFunctions.erf`.
  - `e0318c56b`: Added `SplitMix64.mix64(long)` and updated `TurboQuantHadamardTransform`, `TurboQuantProdCodec`, and `TurboQuantQjlResidual` to reuse `SplitMix64`.
  - `StableNorm.addAll` / `merge` / `copyFrom` added; deleted duplicate `FrequentDirectionsPCA.ScaledSquares` and replaced manual Kahan loops in `DescriptiveStatistics` with `CompensatedSum`.
- [x] Documented `aljabr-numerics` reuse rule in `AGENTS.md` (no private copies of `CompensatedSum`, `erf`/`logGamma`, `SplitMix64`, `StableNorm`, `Tolerance`, etc.).
- [x] Expanded Python-ecosystem foundations (classical ML, SciPy-style stats, autograd-nn, DataFrame bridge):
  - `030e3658e`: Added `StandardScaler`, `TrainTestSplit`, `RidgeRegression`, `RegressionMetrics`, and `ClassificationMetrics` (tie-aware binary `rocAuc`).
  - `7cfa3aa74`: Added `LogisticRegression` (L2 IRLS via SVD), `MinMaxScaler`, and `OneHotEncoder`.
  - `dfb7bb6fb`: Added `NormalDistribution` (`ppf` via Acklam + Halley), `GammaDistribution`, `ChiSquaredDistribution`, `BetaDistribution`, and `StudentTDistribution`.
  - `9a6d4f83f`: Added `HypothesisTests` (`oneSampleTTest`, `twoSampleWelchTTest`).
  - `7e4e7a6d0`: Exposed `relu`, `silu`, `gelu`, `sigmoid`, `tanh`, `exp`, `log`, `sqrt`, `abs`, `pow`, `sum(dim, keepDim)`, `mean(dim, keepDim)`, and `max()` on `Variable` with central finite-difference verification.
  - `3d3ad2b0e`: Added `AutogradLosses` (`mseLoss`, `maeLoss`, `binaryCrossEntropyWithLogits`), `DifferentiableRMSNorm`, and `DifferentiableLayerNorm` with central finite-difference verification.
  - Added `DataFrameAdapter` (`toMatrix`, `toVector`, `toBinaryLabels`, `toDataFrame`) connecting `aljabr-dataframe` directly to `aljabr-classical-ml`.
- [x] Hardened autograd contracts and cross-backend Metal parity:
  - `AutogradContext`: Reject conflicting leaf re-registration in `variable(value, requiresGrad)` and reject adopting a registered leaf in `constant(value)`; added `AutogradContextLifecycleTest` covering conflict rejection, `close()` restoring `requiresGrad`, idempotent `close()`, post-close rejection, and double-backward rejection.
  - `DifferentiableAttention`: Enforced strict rank, `headDim`, `seqK == seqV`, `additiveMask` rank/trailing dim, MHA batch/seq/embedDim match, and square `[embedDim, embedDim]` projections.
  - Split causal attention finite-difference test into independent `dQ`, `dK`, and `dV` checks; added `DifferentiableEmbedding` rank-2 weight and out-of-range index validation tests.
  - `MetalComputeBackend`: Added `indexSelect` and `indexAdd` CPU fallback overrides using `borrowForCpu(...)` in `try`-with-resources; `CrossBackendAutogradParityTest` passes on Apple M4 for RMSNorm, LayerNorm, SwiGLU, MHA, BCEWithLogits, and Embedding (`indexSelect` + `indexAdd`).
  - `DifferentiableAttention` & `AutogradLosses`: Defined fully masked row semantics (strict zero output and zero `dQ`/`dK`/`dV` gradients via detached `rowValidMask` when any row has no valid keys — zero overhead on unmasked fast path); added full right-aligned broadcast validation for `additiveMask`; switched `crossEntropyWithLogits` to `Math.multiplyExact` / `Math.toIntExact`; added shape and `[0, 1]` finite-value validation to `binaryCrossEntropyWithLogits`. Verified by `DifferentiableAttentionMaskedRowTest` (all-padding, causal+padding, `seqQ > seqK`, invalid broadcasts) and `AutogradLossesAndNormsFiniteDifferenceTest`.
- [x] Added multi-class transformer training loss and end-to-end training smoke test:
  - `Variable.logSoftmax(int dim)` (extracted shared `detachedMaxShift(int dim)` helper reused by `softmax` and `logSoftmax`).
  - `AutogradLosses.crossEntropyWithLogits` supporting both soft/one-hot `Variable` targets and `int[]` class indices (rank ≥ 2, e.g. `[batch, classes]` or `[batch, seq, vocab]`).
  - Added large-shift finite-difference test (`AutogradLossesAndNormsFiniteDifferenceTest`), CPU vs Metal parity check (`CrossBackendAutogradParityTest`), and `MiniTransformerTrainingTest` (Embedding → RMSNorm → Causal MHA → Residual → RMSNorm → SwiGLU → Residual → LM Head → Cross-Entropy → Backward → SGD; >50% loss reduction over 12 steps).
- [x] Added `KFold` and `CrossValidation` in `aljabr-classical-ml` (reusing `SplitMix64` and `CompensatedSum` from `aljabr-numerics`) with leak-free `MlPipeline` evaluation for both regression (R²) and classification (accuracy), verified by `CrossValidationTest`.
- [x] Run quantized Metal `Q4_K`/`Q6_K` batch parity tests (`1, 4, 8, 15, 16, 27, 32`) on Apple M4 with real Granite 4.1 3B GGUF weights (`MetalRealGgufQuantizedParityTest`, `ALJABR_METAL_REAL_GGUF`):
  - `Q4_K` (`blk.23.attn_v`, `blk.11.attn_k`, `blk.16.attn_k`, `K=2560, N=512`): **maxRelErr ≤ `5.81e-7`** on B4 (`batch=4, 8, 15`) and **`0.0` (bit-exact)** on MR4 (`batch=1, 16, 27, 32`).
  - `Q6_K` (`blk.19.attn_v`, `blk.28.attn_v`, `K=2560, N=512`): **`0.0` (bit-exact)** across all batch sizes `1, 4, 8, 15, 16, 27, 32`.
  - Mixed `QKV` triple batch (`Q=Q4_K, K=Q4_K, V=Q6_K`): **`0.0` (bit-exact)** across all batch sizes `1, 4, 8, 15, 16, 27, 32`.
- [x] Publish `0.2.0-alpha.2` to `andalus-ai` GitHub Packages (`run 53132905254`, `Publish to GitHub Packages` succeeded). Updated `ci.yml`, `check-api-compatibility.sh`, and `published-consumer-smoke-test.sh` to target `0.2.0-alpha.2` / `andalus-ai/aljabr`.
- [x] Run the full 3x `--rerun-tasks` numerical soak on Apple M4 (JDK 25): all 3 passes succeeded (`72/72` tasks executed per pass, `1m20s` total) across `aljabr-numerics`, `aljabr-linear-algebra`, `aljabr-signal`, `aljabr-classical-ml`, `aljabr-optim`, `aljabr-autograd`, `aljabr-autograd-nn`, `aljabr-tensor`, `aljabr-dataframe`, and `aljabr-backend-cpu`, plus `33/33` Python JMH checks and `18/18` validated baselines.
- [x] Run Metal CI on release candidate tags: added `verify-metal` (`macos-15`, Apple Silicon arm64, JDK 25) as a required gate before publishing in `.github/workflows/publish-packages.yml`, and fixed stale `core/aljabr-gguf-java` paths in `.github/workflows/metal-ci.yml` → `engine/gguf/aljabr-gguf-java`.

## Next development milestones

| Priority | Work | Expected outcome |
|---|---|---|
| **P0** | Release publication and compatibility | **Published** `0.2.0-alpha.2` to `andalus-ai` GitHub Packages; CI baseline updated |
| **P1** | Real-weight Metal `Q4_K`/`Q6_K` parity | **Done** (`MetalRealGgufQuantizedParityTest` on Granite 4.1 3B, Apple M4: `Q4_K ≤ 5.81e-7`, `Q6_K` & mixed `QKV` bit-exact) |
| **P1** | Full numerical soak and Metal release validation | **Done** (3× soak on Apple M4 `72/72` tasks × 3; `verify-metal` release-tag gate added to `publish-packages.yml`) |
| **P2** | `DataFrame ↔ Tensor ↔ Matrix` interoperability | **Done** (`DataFrameAdapter` `cb061cf74`, `MatrixTensorAdapter` `cf88eefe3`) |
| **P2** | CSV, Parquet, Arrow I/O | CSV **done** (`CsvDataFrameIO` `753c27923`); Parquet/Arrow open |
| **P2** | Classical ML pipeline contract | **Done** (`MlPipeline` `6ca4b359b`) |
| **P3** | Differentiable transformer components | **Done** (`AutogradLosses`, `RMSNorm`, `LayerNorm`, `SwiGLU`, `Embedding`, `Attention` — all finite-diff verified) |
| **P3** | CUDA backend parity | Broader hardware support |
| **P3** | JBang and notebook integration | Better developer experience |
