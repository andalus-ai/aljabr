# Factorization and numerical diagnostics

This guide explains which dense factorization to choose and how to interpret its diagnostics. The implementations in this module are double-precision CPU reference algorithms; diagnostic values are tolerance-dependent where stated.

## Quick selection

| Need | Recommended factorization | Why |
|---|---|---|
| Solve a well-conditioned, full-column-rank tall/square least-squares problem | `QRDecomposition` | Householder QR without column-pivoting overhead |
| Estimate numerical rank and inspect dependent columns | `PivotedQRDecomposition` | Greedy column pivoting exposes retained pivots, discarded residual norms and a permutation |
| Handle rank deficiency or a wide matrix; obtain a minimum-norm least-squares solution | `SingularValueDecomposition` | Rank is determined from the singular spectrum and small singular directions are truncated |
| Solve a symmetric positive-definite system | `CholeskyDecomposition` | Specialized factorization for SPD matrices |

These are selection guidelines, not benchmark claims. Actual performance depends on matrix dimensions, conditioning, and the workload.

## Ordinary Householder QR

`QRDecomposition.factor(A)` requires rows >= columns and rejects a numerically small Householder pivot during factorization. It is appropriate when full column rank is expected and a straightforward least-squares solve is wanted.

The factorization is (A=QR). The default tolerance comes from the module's FLOAT64 factorization policy; callers can supply a `Tolerance` explicitly.

- `rankThreshold()` is the absolute pivot cutoff used by the factorization: `absoluteTolerance + relativeTolerance * maxColumnNorm(A)`, where `maxColumnNorm` is the largest original column 2-norm.
- `largestDiagonalMagnitude()` and `smallestDiagonalMagnitude()` report the largest and smallest absolute diagonal entries of R.
- `diagonalConditionEstimate()` is their ratio. It is a cheap diagonal-spread indicator, **not** a spectral condition number or a guaranteed bound on one. The off-diagonal entries of R also affect conditioning.
- `solveLeastSquares(...)` solves full-column-rank systems, including multiple right-hand sides for the matrix overload. It does not provide a rank-deficient minimum-norm solution.

Use SVD if you need the spectral 2-norm condition number rather than this inexpensive indicator.

## Column-pivoted QR

`PivotedQRDecomposition.factor(A)` also requires rows >= columns, but it chooses the largest remaining residual column norm at each step and records an estimated numerical rank. Its factorization convention is (AP=QR); `permutation()` maps factorization-column positions back to original columns.

- `rank()`, `isFullColumnRank()` and `nullity()` describe the estimated rank under the supplied tolerance.
- `rankThreshold()` is `absoluteTolerance + relativeTolerance * maxColumnNorm(A)`. This column-scale differs from SVD's largest-singular-value scale; equal relative tolerances do not guarantee identical rank decisions.
- `largestRetainedDiagonalMagnitude()` and `smallestRetainedDiagonalMagnitude()` describe the retained pivot spread.
- `diagonalConditionEstimate()` is the ratio of those retained pivot magnitudes. It is a pivot-based indicator, **not** a spectral condition number or guaranteed bound.
- `largestDiscardedColumnNorm()` is the largest remaining residual column 2-norm when pivot selection stops (zero when all columns are retained).
- `discardedToRetainedPivotRatio()` compares that discarded residual norm with the smallest retained pivot magnitude. Values nearer one indicate a tighter rank boundary; it is not a singular-value ratio.

Pivoted QR is useful for practical rank screening and understanding which columns are weak or redundant. It is not a substitute for SVD when a robust spectral condition number or SVD-based rank decision is required.

Its least-squares solve methods require full column rank. They do not claim to compute minimum-norm solutions for rank-deficient matrices.

## Singular value decomposition

`SingularValueDecomposition.factor(A)` supports tall, square and wide matrices. The numerical rank is the number of singular values strictly greater than `rankThreshold()`.

- `rankThreshold()` uses the supplied absolute tolerance plus relative tolerance scaled by the largest singular value.
- `largestRetainedSingularValue()` and `smallestRetainedSingularValue()` expose the retained spectral endpoints (both are zero when numerical rank is zero).
- `conditionNumber()` is the spectral 2-norm condition number. It is positive infinity when the matrix is numerically rank deficient under the selected tolerance.
- `effectiveConditionNumber()` is the ratio of the largest to smallest retained singular value. It describes the retained subspace and remains useful when discarded directions make the conventional condition number infinite.
- `pseudoInverse()` and `solve(...)` omit singular directions at or below the rank threshold. The solve APIs therefore provide the SVD-truncated, minimum-norm least-squares solution, including for rank-deficient and wide matrices.

Choose SVD when the distinction between a true spectral quantity and a heuristic factor-diagonal indicator matters.

## Least-squares decision

For (A X \approx B):

1. Choose ordinary QR when (A) is tall/square and full column rank is expected.
2. Choose pivoted QR when you want a rank estimate and column permutation diagnostics, but only use its least-squares solve when it reports full column rank.
3. Choose SVD when rank deficiency or underdetermination is possible, or when a minimum-norm solution is required.

All three support multiple right-hand sides through matrix solve overloads. QR and pivoted QR reject rank-deficient solve requests; SVD truncates singular directions according to its tolerance.

## Example

```java
Matrix a = Matrix.of(new double[][] {
        {1.0, 1.0},
        {2.0, 2.0},
        {3.0, 3.0}
});

// Rank screening and a column-space diagnostic.
PivotedQRDecomposition pivoted = PivotedQRDecomposition.factor(a);
int estimatedRank = pivoted.rank();
double rankBoundary = pivoted.discardedToRetainedPivotRatio();

// Spectral diagnostics and a rank-deficient minimum-norm solution.
SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
double spectralCondition = svd.conditionNumber(); // positive infinity
double retainedCondition = svd.effectiveConditionNumber();
Vector x = svd.solve(Vector.of(1.0, 2.0, 3.0));
```

The numerical rank depends on the chosen tolerance and factorization's scale convention. For decisions that must be comparable across algorithms, configure tolerances deliberately and interpret each algorithm's scale and diagnostics rather than assuming identical thresholds imply identical ranks.
