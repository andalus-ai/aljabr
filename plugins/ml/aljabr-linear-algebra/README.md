# Aljabr Linear Algebra

Dense double-precision CPU reference implementations for foundational linear algebra.

## Included API

- `Vector`: immutable dense vector arithmetic, dot product and stable Euclidean norm.
- `Matrix`: immutable dense row-major matrix arithmetic, transpose, multiplication and matrix norms.
- `LUDecomposition`: partial-pivoting LU factorization, determinant and vector/matrix right-hand-side solves.
- `QRDecomposition`: non-pivoted Householder QR for tall and square matrices, thin Q, factor diagnostics and full-column-rank least-squares solves.
- `PivotedQRDecomposition`: column-pivoted Householder QR for tall and square matrices, estimated numerical rank, permutation, rank-boundary diagnostics and full-column-rank least-squares solves.
- `CholeskyDecomposition`: factorization and solve for symmetric positive-definite matrices, including multiple right-hand sides and log determinant.
- `SingularValueDecomposition`: one-sided Jacobi thin SVD for tall, square and wide matrices, spectral rank/conditioning diagnostics, pseudoinverse and minimum-norm least-squares solves.
- `SymmetricEigenDecomposition`: Jacobi eigendecomposition for real symmetric matrices.
- `HessenbergReduction`: orthogonal Householder similarity reduction of general real square matrices to upper Hessenberg form.
- `RealSchurDecomposition`: shifted-QR real Schur factorization with orthogonal Q and quasi-upper-triangular T.
- `ComplexEigenvalue` and `SchurSpectrum`: real/complex eigenvalue extraction, spectral radius, spectral abscissa, trace and determinant diagnostics.
- `ConditionNumber`: spectral 2-norm condition number, reciprocal condition number and numerical-rank diagnostics derived from SVD.
- `SingularMatrixException`: explicit failure for singular LU/QR solve paths.

## Choosing a factorization

See [Factorization and numerical diagnostics](docs/factorization-guide.md) for a practical comparison of QR, pivoted QR, SVD and Cholesky, including the meaning and limitations of their rank and conditioning diagnostics.

Quick guidance:

- Use ordinary QR when the matrix is tall or square and full column rank is expected.
- Use pivoted QR when you need a relatively inexpensive numerical-rank estimate and column permutation diagnostics.
- Use SVD when rank deficiency, wide matrices, minimum-norm solutions or a spectral condition number matter.
- Use Cholesky only for symmetric positive-definite systems.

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

Hessenberg reduction returns orthogonal Q and H satisfying `H = Q^T * A * Q`; reconstruction is `A = Q * H * Q^T`. It is the preprocessing stage for general real Schur/eigenvalue algorithms, not itself a general eigensolver. For symmetric input, the result is tridiagonal up to round-off.

Condition number is positive infinity when the matrix is numerically rank deficient under the supplied tolerance. Rectangular matrices are supported; full rank means rank equals `min(rows, columns)`.

The module depends only on `:plugins:ml:aljabr-numerics`. These are transparent CPU reference algorithms, not optimized BLAS/LAPACK replacements. Sparse matrix storage/solvers and iterative Krylov methods remain future milestones.
