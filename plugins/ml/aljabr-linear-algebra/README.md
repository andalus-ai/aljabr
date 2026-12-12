# Aljabr Linear Algebra

Dense double-precision CPU reference implementations for foundational linear algebra.

## Included API

- `Vector`: immutable dense vector arithmetic, dot product, and 1-, 2- and infinity-norms (the Euclidean norm is overflow/underflow-safe).
- `Matrix`: immutable dense row-major matrix arithmetic, transpose, multiplication, diagonal/outer-product factories, row/column/diagonal/submatrix access, trace, symmetry check, 1-/Frobenius/infinity norms and non-negative integer powers.
- `LUDecomposition`: partial-pivoting LU factorization, determinant, vector/matrix right-hand-side solves and explicit inverse.
- `QRDecomposition`: non-pivoted Householder QR for tall and square matrices, thin Q, factor diagnostics and full-column-rank least-squares solves.
- `PivotedQRDecomposition`: column-pivoted Householder QR for tall and square matrices, estimated numerical rank, permutation, rank-boundary diagnostics and full-column-rank least-squares solves.
- `CholeskyDecomposition`: factorization and solve for symmetric positive-definite matrices, including multiple right-hand sides, log determinant, explicit inverse and `O(n^2)` rank-one update/downdate.
- `LDLTDecomposition`: Bunch-Kaufman `P*A*P^T = L*D*L^T` for symmetric (possibly indefinite) matrices with 1x1/2x2 pivots, solves, inertia (positive/negative/zero eigenvalue counts), determinant sign/log-magnitude and explicit inverse.
- `SingularValueDecomposition`: one-sided Jacobi thin SVD for tall, square and wide matrices, spectral rank/conditioning diagnostics, pseudoinverse and minimum-norm least-squares solves.
- `SymmetricEigenDecomposition`: Jacobi eigendecomposition for real symmetric matrices.
- `HessenbergReduction`: orthogonal Householder similarity reduction of general real square matrices to upper Hessenberg form.
- `RealSchurDecomposition`: shifted-QR real Schur factorization with orthogonal Q and quasi-upper-triangular T.
- `ComplexEigenvalue` and `SchurSpectrum`: real/complex eigenvalue extraction, spectral radius, spectral abscissa, trace and determinant diagnostics.
- `RealSchurSolver`, `RealSchurForm` and `Eigenvalue`: the Francis double-shift real Schur factorization with convergence diagnostics, a validated `A = Q*T*Q^T` value type and the canonical eigenvalue record.
- `EigenDecomposition` and `ComplexVector`: eigenvalues and unit-norm right eigenvectors (real or complex) of general real square matrices, built on the Schur chain above, with per-pair residual diagnostics.
- `MatrixExponential`: `exp(A)` by scaling and squaring with a degree-13 Pade approximant.
- `LinearOperator`, `KrylovOptions`, `KrylovResult`, `ConjugateGradient` and `Gmres`: matrix-free preconditioned CG (symmetric positive definite) and restarted right-preconditioned GMRES (general) with explicit termination states and true-residual reporting.
- `ConditionNumber`: spectral 2-norm condition number, reciprocal condition number and numerical-rank diagnostics derived from SVD.
- `SingularMatrixException`: explicit failure for singular LU/QR solve paths.

## Choosing a factorization

See [Factorization and numerical diagnostics](docs/factorization-guide.md) for a practical comparison of QR, pivoted QR, SVD and Cholesky, including the meaning and limitations of their rank and conditioning diagnostics.

Quick guidance:

- Use ordinary QR when the matrix is tall or square and full column rank is expected.
- Use pivoted QR when you need a relatively inexpensive numerical-rank estimate and column permutation diagnostics.
- Use SVD when rank deficiency, wide matrices, minimum-norm solutions or a spectral condition number matter.
- Use Cholesky only for symmetric positive-definite systems.
- Use LDL^T for symmetric systems that may be indefinite (for example KKT/saddle-point systems), or when the inertia of a symmetric matrix is needed.
- Use `SymmetricEigenDecomposition` for symmetric eigenproblems and `EigenDecomposition` for general ones; the latter returns complex eigenvectors for complex eigenvalues and cannot promise independent eigenvectors for defective matrices.
- Use `ConjugateGradient` or `Gmres` when only products with `A` are available or the system is too structured to factor; use a factorization when `A` is small and dense.

## Examples

```java
Matrix a = Matrix.of(new double[][]{{0, 2}, {1, 1}});
Vector b = Vector.of(4, 3);
Vector x = LUDecomposition.factor(a).solve(b);

ConditionNumber diagnostics = ConditionNumber.of(a);
double condition = diagnostics.twoNorm();

HessenbergReduction reduction = HessenbergReduction.reduce(a);
Matrix h = reduction.hessenberg();
```

```java
// Symmetric indefinite system and its inertia.
LDLTDecomposition ldlt = LDLTDecomposition.factor(Matrix.of(new double[][]{{0, 1}, {1, 0}}));
LDLTDecomposition.Inertia inertia = ldlt.inertia();      // 1 positive, 1 negative, 0 zero
Vector y = ldlt.solve(Vector.of(3, 5));

// General eigenproblem with a complex pair.
Matrix rotation = Matrix.of(new double[][]{{0, -1}, {1, 0}});
EigenDecomposition eigen = EigenDecomposition.factor(rotation);
Eigenvalue lambda = eigen.eigenvalues().get(0);          // +i (positive imaginary part first)
ComplexVector v = eigen.eigenvector(0);                  // unit norm, A*v = lambda*v
double residual = eigen.maxRelativeResidual(rotation);   // ~ machine epsilon

// Matrix-free conjugate gradients for a symmetric positive-definite operator.
KrylovResult result = ConjugateGradient.solve(LinearOperator.of(spd), b);
if (!result.converged()) { /* inspect result.termination() and result.residualNorm() */ }

Matrix expA = MatrixExponential.of(a);
```

`EigenDecomposition` orders eigenvalues by real-Schur block (no sorting), places each complex-conjugate pair adjacently with the positive-imaginary eigenvalue first, and normalizes eigenvectors to unit Euclidean norm (for a complex eigenvector the largest-magnitude component is real and positive). A small residual shows each pair is backward stable; it does **not** show the eigenvectors are independent, which fails for defective matrices (see the class Javadoc). Krylov results always report the true residual `||b - A*x||`, and non-convergence is a returned termination state, never a silent wrong answer.

Hessenberg reduction returns orthogonal Q and H satisfying `H = Q^T * A * Q`; reconstruction is `A = Q * H * Q^T`. It is the preprocessing stage for general real Schur/eigenvalue algorithms, not itself a general eigensolver. For symmetric input, the result is tridiagonal up to round-off.

Condition number is positive infinity when the matrix is numerically rank deficient under the supplied tolerance. Rectangular matrices are supported; full rank means rank equals `min(rows, columns)`.

The module depends only on `:plugins:ml:aljabr-numerics`. These are transparent CPU reference algorithms, not optimized BLAS/LAPACK replacements. Sparse matrix storage and further Krylov methods (for example BiCGSTAB) and incomplete-factorization preconditioners remain future milestones; `LinearOperator` is the extension point for them.
