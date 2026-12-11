# Factorization and numerical diagnostics

This guide explains which dense factorization to choose and how to interpret its diagnostics. The implementations in this module are double-precision CPU reference algorithms; diagnostic values are tolerance-dependent where stated.

## Quick selection

| Need | Recommended factorization | Why |
|---|---|---|
| Solve a well-conditioned, full-column-rank tall/square least-squares problem | `QRDecomposition` | Householder QR without column-pivoting overhead |
| Estimate numerical rank and inspect dependent columns | `PivotedQRDecomposition` | Greedy column pivoting exposes retained pivots, discarded residual norms and a permutation |
| Handle rank deficiency or a wide matrix; obtain a minimum-norm least-squares solution | `SingularValueDecomposition` | Rank is determined from the singular spectrum and small singular directions are truncated |
| Solve a symmetric positive-definite system | `CholeskyDecomposition` | Specialized factorization for SPD matrices |
| Solve a symmetric system that may be indefinite, or count positive/negative eigenvalues | `LDLTDecomposition` | Bunch-Kaufman pivoting keeps symmetry and bounds growth; inertia follows from the pivots |
| Eigenvalues and eigenvectors of a general (non-symmetric) matrix | `EigenDecomposition` | Real Schur form plus back substitution; complex pairs yield complex eigenvectors |
| Solve `A*x=b` using only products with `A` | `ConjugateGradient` (SPD) or `Gmres` (general) | Matrix-free Krylov methods with explicit termination states |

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

## Symmetric indefinite systems (LDL^T)

`LDLTDecomposition.factor(A)` computes `P*A*P^T = L*D*L^T` for a symmetric matrix by Bunch-Kaufman partial pivoting (the same pivot test as LAPACK `xSYTF2`). `L` is unit lower triangular and `D` is block diagonal with 1x1 and 2x2 blocks; `permutation()` gives `p` with `(P*A*P^T)(i,j) = A(p[i], p[j])`.

- Use it instead of Cholesky when the matrix may be indefinite (for example KKT/saddle-point systems `[[H, C^T], [C, 0]]`, whose inertia is `(n, m, 0)` for SPD `H` and full-row-rank `C`), and instead of LU when symmetry should be exploited.
- `inertia()` counts positive, negative and zero eigenvalues by Sylvester's law of inertia. It is computed from the *computed* pivots: only an exactly zero pivot is reported as a zero eigenvalue, so for numerically singular matrices the classification of near-zero eigenvalues follows round-off-level pivot signs. It is not a rank-revealing decomposition; use SVD when that matters.
- `isSingular()` is true only for an exactly singular pivot block, and `solve(...)` then throws `SingularMatrixException`. Near-singularity is not detected; judge it with a condition estimate.
- `determinantSign()`, `logAbsDeterminant()` and `determinant()` avoid overflow where the log form is used.

## General eigenproblems

`EigenDecomposition.factor(A)` returns `A*v = lambda*v` pairs for any real square matrix. It reduces `A` to real Schur form `A = Q*T*Q^T` with `RealSchurSolver`, reads eigenvalues from the blocks of `T`, and obtains eigenvectors by back substitution on `T` (in complex arithmetic) followed by multiplication by `Q`, the approach of LAPACK `xGEEV`/`xTREVC`.

- Eigenvalues are in Schur block order. A complex-conjugate pair occupies two adjacent indices, positive imaginary part first; the second eigenvector is the conjugate of the first. Real eigenvalues have exactly real eigenvectors.
- Every eigenvector has unit Euclidean norm. A complex eigenvector's largest-magnitude component is real and positive; real eigenvectors keep an arbitrary sign.
- `relativeResiduals(A)` reports `||A*v - lambda*v||_2 / ||A||_F` per pair. Values near machine epsilon mean each pair is backward stable.
- **Defective matrices**: for an eigenvalue with fewer independent eigenvectors than its multiplicity (for example a Jordan block), the returned eigenvectors are finite but nearly parallel, and the residual is still tiny. A small residual therefore does not establish that `V` is well conditioned or that `A = V*D*V^-1` is a usable diagonalization. No eigenvalue or eigenvector condition numbers are provided.
- Repeated or clustered eigenvalues use LAPACK-style perturbed pivots instead of dividing by zero; intermediate quotients that would overflow rescale the partial solution rather than produce infinities.
- A Schur iteration that does not converge raises `ArithmeticException`; it does not return partial results.
- For symmetric matrices prefer `SymmetricEigenDecomposition`, which guarantees real eigenvalues and orthonormal eigenvectors.

## Iterative solvers

`ConjugateGradient` (symmetric positive definite) and `Gmres` (general, restarted, right-preconditioned) operate on a `LinearOperator`, so `A` may be a dense `Matrix` (`LinearOperator.of(...)`) or any matrix-free map. A preconditioner is an operator applying an approximation of `A^-1`; `LinearOperator.jacobiPreconditioner(A)` is provided for the diagonal case.

- Convergence means the **true** residual satisfies `||b - A*x||_2 <= max(relativeTolerance*||b||_2, absoluteTolerance)`. CG verifies this against the recomputed residual and restarts from it if the recurrence residual had drifted; GMRES recomputes the residual at the start of every cycle.
- `KrylovResult.termination()` is `CONVERGED`, `MAX_ITERATIONS` or `BREAKDOWN`. CG reports `BREAKDOWN` for non-positive curvature (the operator is not SPD) or a non-positive-definite preconditioner; GMRES reports it for a numerically singular projected least-squares problem, such as a singular `A` with an inconsistent right-hand side. The returned solution is the best iterate, but only `converged()` results should be used as solutions.
- Restarted GMRES can stagnate (it reports `MAX_ITERATIONS`); increase `restart` or add a preconditioner. Memory is `O(restart * n)`.
- CG cannot verify symmetry or definiteness of a matrix-free operator up front; use `Matrix.isSymmetric(...)` for dense input and rely on `BREAKDOWN` otherwise.

## Matrix exponential

`MatrixExponential.of(A)` uses scaling and squaring with a degree-13 Pade approximant (Higham 2005). It is accurate for well-behaved inputs, but like any matrix function its accuracy is limited by the conditioning of `exp` for strongly non-normal matrices or large norms, and overflow of the result raises `ArithmeticException`.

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
