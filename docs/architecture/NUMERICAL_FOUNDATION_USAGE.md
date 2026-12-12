# Numerical Foundation: Internal Usage and Consumer Boundaries

**Status:** Repository-backed architecture guidance  
**Baseline:** 2026-12-04  
**Scope:** Existing Aljabr numerical, linear-algebra, tensor, neural-network and optimizer modules

This document describes how numerical and linear-algebra capabilities should be reused inside Aljabr. It records the current Gradle dependency edges separately from the intended capability relationships. A source file or package is not proof that a capability is integrated, validated or production-ready.

## 1. Current module ownership

| Existing Gradle project | Owns | Current role |
|---|---|---|
| `:plugins:ml:aljabr-numerics` | Numerical precision, tolerances, finite-value checks, deterministic random-source contracts, shared scalar special functions (`erf`, `erfc`) | Small, dependency-light numerical foundation |
| `:plugins:ml:aljabr-linear-algebra` | Dense `Matrix` / `Vector`, factorizations, eigen/Schur routines, condition diagnostics and least-squares solvers | General-purpose dense linear algebra |
| `:plugins:ml:aljabr-signal` | Optional spectral-analysis primitives: complex and real FFT of any length, tapering windows | Dependency-free module shared by audio front ends and other spectral consumers |
| `:plugins:ml:aljabr-tensor` | N-dimensional shapes/dtypes, tensor semantics, storage, memory ownership, tensor operations and backend interaction | Tensor computation foundation |
| `:plugins:ml:aljabr-nn` | Neural-network layers, parameters, normalization, attention and composition primitives | Tensor-based neural primitives |
| `:plugins:ml:aljabr-optim` | Optimizer algorithms and optimizer state | Tensor/parameter update algorithms |

Do not create another generic numerical-foundation project or move algorithms merely to make the package hierarchy look more uniform. Preserve these project coordinates unless a real consumer or lifecycle boundary justifies a change.

## 2. Verified Gradle dependency edges

The current build scripts establish these direct relationships:

```text
aljabr-numerics
       ↑ api
aljabr-linear-algebra

aljabr-tensor
       ↑ api
aljabr-nn
       ↑ api
aljabr-optim
```

More precisely:

- `:plugins:ml:aljabr-linear-algebra` exports `:plugins:ml:aljabr-numerics` with Gradle `api`. This is appropriate because public factorization APIs expose the shared `Tolerance` contract.
- `:plugins:ml:aljabr-numerics` currently has no production dependency; its test dependency is JUnit.
- `:plugins:ml:aljabr-signal` has no production dependency (not even Numerics); its test dependency is JUnit. It is an optional extension, consistent with the scope document's "signal-processing ... through optional modules".
- `:plugins:ml:aljabr-tensor` currently exports diagnostics and does not declare a production dependency on Numerics or Linear Algebra.
- `:plugins:ml:aljabr-nn` exports Tensor because its public neural APIs use tensor types.
- `:plugins:ml:aljabr-optim` exports NN and Tensor because optimizer APIs operate on parameters and tensors.

These edges describe the current build scripts, not every transitive edge in the complete Gradle graph. Refresh with `./gradlew projects` and dependency reports before changing them.

## 3. Reuse policy by capability

### Numerical foundation

Use Numerics for reusable scalar-level semantics that are genuinely shared across algorithms:

- tolerance and precision policy;
- finite-value and argument validation;
- deterministic random-source contracts;
- future stable scalar helpers only when multiple consumers need the same semantics.

Do not turn Numerics into a dumping ground for every math helper. Keep tensor dtype, shape, device, storage and memory-lifetime semantics in Tensor.

### Linear algebra

Use Linear Algebra when an algorithm is mathematically a matrix/vector algorithm and benefits from its factorization or solver semantics:

- solve linear systems with LU or Cholesky where assumptions permit;
- solve least-squares problems with QR or SVD rather than explicitly forming an inverse;
- use SVD/eigen decomposition for rank, spectral and dimensionality-reduction algorithms;
- use condition and backward-error diagnostics to explain numerical reliability.

Do not use explicit matrix inversion as a substitute for solving a system.

### Tensor, neural networks and optimizers

Tensor remains the execution and data abstraction for N-dimensional, dtype-aware, backend-aware workloads.

- Tensor operations should execute through Tensor/backend contracts; do not convert every tensor operation to dense `Matrix` or `Vector`.
- Neural layers should use tensor kernels for forward/backward computation, reductions and normalization. Their mathematical similarity to matrix algorithms does not justify introducing dense linear-algebra object conversions in hot paths.
- Optimizers such as AdamW, SGD and RMSProp should remain tensor/parameter algorithms. They should reuse common numerical semantics when a real shared contract exists, not depend on LU/QR/Cholesky by default.
- Algorithms such as least-squares regression, PCA, spectral clustering or covariance decomposition are natural Linear Algebra consumers when those capabilities are introduced. They should be implemented as focused domain capabilities, not added to Tensor or NN merely to force a dependency edge.

## 4. Intended consumer map

| Consumer capability | Reuse from Numerics | Reuse from Linear Algebra | Reuse from Tensor |
|---|---|---|---|
| Linear-system solving | Tolerances, finite checks | LU, Cholesky, QR/SVD as appropriate | Optional explicit tensor adapter |
| Least-squares regression | Tolerances and diagnostics | QR/SVD least-squares APIs | Optional tensor-facing input/output adapter |
| PCA / spectral methods | Tolerances, deterministic fixtures | SVD/eigen decomposition | Optional tensor conversion boundary |
| Statistics / covariance | Stable scalar semantics where needed | Matrix factorizations/eigen methods where mathematically appropriate | Not a mandatory dependency |
| Neural-network layers | Shared scalar validation only where useful | No default dense-object dependency | Primary computation contract |
| Gradient optimizers | Shared finite/tolerance semantics where useful | Only for algorithms with a genuine linear-system subproblem | Primary parameter/gradient contract |
| Scientific algorithms | Precision, tolerances, deterministic random sources | Solvers and decompositions as required | Only for tensor-shaped workloads |
| Audio / spectral features | None | None | Not required; operates on `double[]` frames |

This is a consumer guide, not a mandate to add every row as a module. A capability should be added only with a coherent public API, an actual consumer, algorithm-specific reference tests and an independently useful dependency boundary.

## 5. Adapter boundary

If a Tensor consumer needs a Linear Algebra algorithm, introduce an explicit adapter at the consumer boundary:

1. Validate dtype, shape, layout, device and numerical policy.
2. Make any host materialization or conversion explicit and observable.
3. Call the canonical Aljabr Linear Algebra implementation.
4. Convert the result back only when the consumer's contract requires a Tensor.
5. Document precision changes, copying, ownership, and unsupported shapes/devices.

Do not make Linear Algebra depend on Tensor just to provide this bridge. Do not make Tensor depend on the entire Linear Algebra artifact unless Tensor itself acquires a concrete public feature that requires it. A small optional adapter artifact is justified only when multiple consumers share a stable conversion contract.

## 6. Dependency rules

1. Numerics must remain small and independent of domain capabilities, model formats, accelerator SDKs and serving runtimes.
2. Linear Algebra may depend on Numerics; Numerics must never depend on Linear Algebra.
3. Tensor must not depend on dense Linear Algebra for ordinary tensor execution.
4. NN and Optim remain Tensor-oriented; add Linear Algebra only for a demonstrated algorithmic need.
5. Use Gradle `api` only when dependency types occur in public signatures or are otherwise part of the public compile contract; use `implementation` for internal use.
6. Keep pure Java reference behavior available. Optional Vector API, FFM/native and accelerator implementations must preserve documented semantics and pass conformance tests.
7. Never duplicate a canonical algorithm inside a higher-level capability. Add a narrow adapter or wrapper that preserves Aljabr-owned contracts instead.
8. Do not claim integration merely because two modules are both included in the build.

## 7. Implementation sequence

1. Preserve and test the existing Numerics → Linear Algebra public dependency.
2. Audit current consumers for duplicated scalar tolerance, validation and random-source logic before adding direct Numerics dependencies elsewhere.
3. Select one real Linear Algebra consumer with a well-defined numerical contract. Least-squares regression or PCA are strong candidates, but only if a corresponding capability/API is in scope.
4. Add that consumer as a focused capability and depend on Linear Algebra using the narrowest Gradle configuration that matches its public API.
5. Add reference fixtures, edge cases, scale/conditioning tests and consumer-level integration tests.
6. Add Tensor adapters only when a tensor-facing consumer requires them; test copy/aliasing, dtype, device and numerical parity.
7. Refresh the capability inventory and resolved dependency reports after each integration.

## 8. Current evidence and limitations

The current repository source includes Numerics contracts; dense Linear Algebra implementations for LU, QR, Cholesky, SVD, eigen/Schur and least-squares; Tensor abstractions and operations; neural primitives; and optimizer algorithms.

Static inspection of the five module build scripts confirms the dependency edges in section 2. This review did not execute Gradle, inspect a resolved dependency graph, run tests or establish runtime performance. The existing source-level capabilities should not be described as integrated into every consumer until the corresponding implementation and tests exist.


## 9. PCA algorithm stability

Batch and streaming PCA expose the same fitted-model contract but use different decompositions: batch PCA applies SVD directly to centered observations, while streaming PCA diagonalizes accumulated covariance. Covariance formation squares the spectral condition number, so near-degenerate weak directions may be lost earlier in streaming mode. Algorithm selection guidance, comparison methodology and the limits of tolerance tuning are documented in [Streaming PCA: Numerical Stability and Algorithm Selection](STREAMING_PCA_NUMERICAL_STABILITY.md).


## 10. Bounded-memory approximate PCA

The proposed Frequent-Directions alternative is documented separately in [Frequent-Directions PCA: Design and Numerical Contract](FREQUENT_DIRECTIONS_PCA_DESIGN.md). Its buffered compression convention, Welford centering rows, centered merge correction and published merge-error theorem have been specified against the cited reference. It remains a design proposal, not an implemented capability, and must remain separate from exact-covariance streaming PCA.
