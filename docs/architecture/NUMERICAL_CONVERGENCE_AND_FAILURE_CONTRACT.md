# Numerical convergence and failure contracts

This document records the current contract across Aljabr's numerical linear algebra and tensor execution layers. It is intentionally not a universal solver API: convergence criteria are properties of individual algorithms and problem semantics.

## 1. Separate three kinds of outcome

1. **Input or domain failure**: invalid shape, non-finite input where prohibited, violated mathematical preconditions, or invalid tolerance. Reject before returning a numerical result, normally with `IllegalArgumentException` or the established domain exception.
2. **Numerical representability failure**: a mathematically required intermediate or output cannot be represented as a finite `double`. Fail explicitly with `ArithmeticException` (or the established specialized numerical exception). Do not silently clamp, substitute zero, or return NaN as a success value.
3. **Iteration budget exhaustion**: the algorithm has produced a useful partial state but has not met its own convergence condition. The API may either return an explicitly non-converged result or fail fast; it must never present an unconverged result as converged.

These are not interchangeable. In particular, a small reconstruction residual does not prove that an iterative algorithm has reached its required canonical form.

## 2. Existing algorithm contracts

| Algorithm | Convergence / acceptance rule | Budget exhaustion |
|---|---|---|
| One-sided Jacobi SVD | Maximum normalized correlation between distinct working columns is at or below a dimensionless threshold derived from the relative tolerance (minimum floor: `1e-15`). Absolute tolerance is used for numerical-rank decisions, not this scale-free criterion. | Fails fast with `ArithmeticException` after at most 100 sweeps. The exception reports sweeps, final maximum correlation, and threshold. |
| Real Schur iteration | Matrix reaches real upper quasi-triangular form under its scale-aware subdiagonal deflation rule; irreducible 2x2 blocks are retained only for complex-conjugate pairs. | Returns `RealSchurSolver.Result` with `converged() == false`. Partial factors and reconstruction/orthogonality diagnostics remain inspectable; `asSchurForm()` and `eigenvalues()` reject the partial result. |
| Householder QR, Cholesky, LU and related direct factorizations | Validate their mathematical preconditions and pivot/rank conditions. They are not iterative solvers and must not grow artificial iteration/convergence settings. | Fail through their established domain or arithmetic exceptions when the factorization cannot be completed. |

The SVD and Schur APIs intentionally differ on iteration exhaustion: SVD currently exposes no partial-factor result, while Schur explicitly does. Do not normalize this difference by adding a global convergence switch or wrapping both in a generic result type without a concrete consumer need.

## 3. Residuals and diagnostics

- A residual is meaningful only with its definition and normalization stated. Keep raw norms distinct from normalized residuals; record the denominator actually used and whether a caller-supplied floor was applied.
- Use stable norm accumulation for Euclidean/Frobenius norms where intermediate overflow or underflow is avoidable.
- Do not infer algorithm convergence from a residual alone. For Schur, quasi-triangular structure is the convergence condition; reconstruction residual and orthogonality error are quality diagnostics.
- Preserve algorithm-specific measurements (for example, SVD maximum column correlation and Schur iteration count) alongside shared rank/conditioning snapshots. A shared diagnostics snapshot must not erase the producing algorithm's threshold semantics.
- Rank thresholds, convergence thresholds, symmetry tolerances, and residual normalization floors serve different purposes. Do not reuse one value merely because all are represented as `double`.

## 4. Tensor and backend boundary

The core `Tensor` abstraction describes tensor values, layouts, devices, storage ownership, and operations. It is not a solver-result abstraction and should not own algorithm-specific convergence policy.

- Synchronous tensor operations either return a valid tensor or fail explicitly. They must not encode backend failure as a plausible tensor containing silently substituted values.
- Asynchronous execution completion, cancellation, and provider failure belong to the execution lifecycle contracts, not to numerical convergence diagnostics.
- A tensor operation that internally uses an iterative numerical algorithm must expose that algorithm's convergence outcome through the owning higher-level numerical API. It must not silently weaken the algorithm's criterion at the backend boundary.
- Backend-specific kernel availability or unsupported dtype/layout is a capability/dispatch failure, not non-convergence.
- Preserve the existing storage ownership and lifetime rules on both success and failure; a failed operation must not leak or transfer partially initialized output storage.

## 5. Requirements for new iterative algorithms

Every new iterative routine should document and test:

1. The exact measured quantity (including scaling/normalization).
2. The stopping inequality and how user precision settings influence it.
3. The maximum iteration/sweep budget and whether zero budget is valid.
4. The behavior on exhaustion: fail-fast or explicit partial result.
5. Which diagnostics remain valid on a partial result and which operations must reject it.
6. How non-finite inputs, intermediate overflow, and output underflow are handled.
7. Scale-sensitive regression cases and at least one stagnation or exhaustion case where practical.

Do not add a shared convergence abstraction until at least two real consumers need the same semantics beyond carrying an algorithm-specific metric. Prefer small immutable diagnostics records and existing `Tolerance`/`StableNorm` primitives over a generic solver framework.
