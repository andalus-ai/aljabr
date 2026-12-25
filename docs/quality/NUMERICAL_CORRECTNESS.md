# Numerical correctness and validation

Aljabr's numerical behavior is part of its public contract. An optimized kernel,
execution graph, or accelerator provider is correct only when its results meet
the documented mathematical and precision requirements. Performance does not
substitute for correctness.

## Scope

This policy applies to numerical primitives and their consumers, including:

- scalar and tensor arithmetic, reductions, and matrix multiplication;
- linear algebra solvers and decompositions;
- normalization, activations, attention, and other neural-network operators;
- automatic differentiation and optimizer primitives;
- CPU, Vector API, Metal, CUDA, and other execution providers.

A capability is validated only on providers and data types that actually
implement it. Unsupported operations must be reported as unsupported rather
than silently counted as passing.

## Comparison contract

Use the existing `tech.kayys.aljabr.numerics.Tolerance` contract for
floating-point comparisons:

```
abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))
```

This is a symmetric comparison. It deliberately differs from a
reference-directed comparison that scales only by the expected value. Preserve
this contract when using the shared test assertions.

The current `NumericalPrecision` defaults are starting points, not universal
error guarantees:

| Precision | Absolute tolerance | Relative tolerance |
|---|---:|---:|
| FLOAT32 | 1e-6 | 1e-5 |
| FLOAT64 | 1e-12 | 1e-10 |

Choose tolerances according to the operation, input scale, conditioning,
accumulation strategy, and backend. Decomposition residuals, iterative solver
stopping criteria, and cross-device parity may need different policies. Tests
should state why a tolerance is appropriate instead of widening it merely to
make a failing implementation pass.

NaN never compares close, even to NaN. Equal signed infinities compare close;
unequal infinities do not. Signed zero compares equal under ordinary floating
point equality.

## Shared test assertions

The numerics module publishes reusable assertions through its Gradle
`testFixtures` variant. They are test-only and must not become production
dependencies:

```kotlin
plugins {
    `java-test-fixtures`
}

dependencies {
    testImplementation(testFixtures(project(":plugins:ml:aljabr-numerics")))
}
```

Use `tech.kayys.aljabr.testing.numerics.NumericalAssertions` for scalar,
vector, matrix, and finite-value checks. Pass an explicit `Tolerance` to each
comparison. Keep operation-specific assertions close to the operation tests.

## Independent references

Do not validate an optimized implementation by comparing it only with another
path that shares the same kernel or algorithm. Prefer, in order:

1. mathematical identities, invariants, and residuals;
2. a simple independent scalar/CPU reference implementation;
3. an established numerical library in test scope when useful;
4. cross-provider comparisons as additional evidence.

A reference implementation should be simple enough to audit and structurally
independent from the optimized path. External numerical libraries are optional
test dependencies only; they must not leak into Aljabr's production runtime.

## Required edge cases

Add relevant cases for each operation, including:

- zero, signed zero, negative values, and singleton dimensions;
- very small and very large finite magnitudes;
- overflow, underflow, and subnormal values;
- NaN and positive/negative infinity where the API defines behavior;
- non-contiguous layouts, broadcasting, and degenerate shapes where supported;
- ill-conditioned and rank-deficient inputs for numerical algorithms.

Do not impose behavior for unsupported shapes or dtypes without first defining
the API contract.

## Mathematical invariants

Prefer invariants over element-wise equality when outputs are not unique.
Examples:

- QR: reconstruction and orthogonality;
- SVD: reconstruction, orthogonality, and ordered non-negative singular values;
- eigen decomposition: eigenpair residuals, not identical eigenvector signs;
- Cholesky: reconstruction for symmetric positive-definite inputs;
- linear solves: normalized residual of `A x - b`;
- softmax: finite outputs and normalized row sums for valid finite inputs;
- FFT: forward/inverse reconstruction within a precision-aware tolerance;
- autograd: analytical gradients checked against finite differences or
  directional derivatives away from nondifferentiable points.

## Reproducibility and reporting

Randomized tests must use explicit seeds and include the seed and relevant
input dimensions in failure diagnostics. Preserve minimized failing inputs as
deterministic regression cases. Keep numerical correctness results separate
from performance benchmarks; a faster result is not evidence of a more correct
result.

Backend test reports should identify the operation, dtype, provider, tolerance,
and whether the check used an independent reference, invariant, or parity
comparison. Do not describe a provider as validated for an operation that was
not exercised.


## CI quality gates

The `.github/workflows/numerical-validation.yml` workflow provides a focused
correctness gate for pull requests and pushes affecting the numerical
foundation, tensor, linear algebra, CPU backend, or this policy:

- Pull-request gate: numerics, linear algebra, tensor, and CPU backend test
  tasks on JDK 25.
- Scheduled/manual soak: reruns those same suites three times with Gradle
  `--rerun-tasks` and retains JUnit/HTML diagnostics as workflow artifacts.
- Hardware-specific Metal validation remains in `metal-ci.yml`; this CPU
  workflow does not count provider fallbacks as native accelerator passes.

The autograd finite-difference validation test is present, but the autograd
module is excluded from the default Gradle project graph because its current
integration dependencies are not yet available in-tree or published. It must
not be reported as part of this default CI gate until that module can be built
reliably. When that dependency boundary is resolved, add its test task to the
focused gate explicitly.
