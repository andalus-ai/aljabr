package tech.kayys.aljabr.linalg;

import java.util.List;
import java.util.Objects;

/**
 * Iterative real Schur decomposition using Hessenberg reduction, implicit
 * single-shift QR steps, Francis double-shift steps, and scale-aware deflation.
 *
 * <p>The returned factors follow {@code A = Q*T*Q^T}. A converged {@code T}
 * is upper quasi-triangular, with 1x1 real blocks and 2x2 blocks for complex
 * conjugate pairs. Unlike factorization routines that fail fast, this solver
 * returns a partial {@link Result} when its iteration budget is exhausted;
 * callers must check {@link Result#converged()} before consuming eigenvalues
 * or constructing a {@link RealSchurForm}. Reconstruction and orthogonality
 * diagnostics remain available for partial results.</p>
 */
public final class RealSchurSolver {
    private static final double DEFAULT_RELATIVE_TOLERANCE = Math.ulp(1.0);
    private static final int DEFAULT_MAX_ITERATIONS_PER_MATRIX_SIZE = 1000;

    private RealSchurSolver() {
    }

    /** Decomposes a real square matrix using default convergence settings. */
    public static Result decompose(Matrix matrix) {
        Objects.requireNonNull(matrix, "matrix");
        int n = matrix.rows();
        return decompose(matrix, Math.max(1, DEFAULT_MAX_ITERATIONS_PER_MATRIX_SIZE * n),
                DEFAULT_RELATIVE_TOLERANCE);
    }

    /**
     * Decomposes a real square matrix.
     *
     * @param matrix input matrix
     * @param maxIterations maximum number of QR steps across the whole matrix
     * @param relativeTolerance relative subdiagonal deflation tolerance
     * @return Schur iteration result, including convergence diagnostics
     */
    public static Result decompose(
            Matrix matrix, int maxIterations, double relativeTolerance) {
        Objects.requireNonNull(matrix, "matrix");
        if (matrix.rows() != matrix.columns()) {
            throw new IllegalArgumentException("real Schur decomposition requires a square matrix");
        }
        if (maxIterations < 0) {
            throw new IllegalArgumentException("maxIterations must be non-negative");
        }
        if (!Double.isFinite(relativeTolerance)
                || relativeTolerance < 0.0 || relativeTolerance > 1.0) {
            throw new IllegalArgumentException("relativeTolerance must be finite and in [0, 1]");
        }

        SchurPermutation.Result isolation = SchurPermutation.isolate(matrix);
        int n = matrix.rows();
        if (isolation.low() != 0 || isolation.high() != n - 1) {
            Matrix permuted = isolation.matrix();
            Matrix embedded = Matrix.identity(n);
            boolean activeConverged = true;
            int iterations = 0;

            if (isolation.low() <= isolation.high()) {
                Matrix active = submatrix(permuted, isolation.low(), isolation.high());
                Result activeResult = decompose(active, maxIterations, relativeTolerance);
                embedded = embedOrthogonal(n, isolation.low(), activeResult.orthogonal());
                activeConverged = activeResult.converged();
                iterations = activeResult.iterations();
            }

            Matrix schur = embedded.transpose().multiply(permuted).multiply(embedded);
            Matrix orthogonal = isolation.orthogonal().multiply(embedded);
            double residual = reconstructionResidual(matrix, schur, orthogonal);
            double orthogonality = orthogonalityError(orthogonal);
            return new Result(schur, orthogonal, iterations, activeConverged, residual, orthogonality);
        }

        HessenbergDecomposition reduction = HessenbergDecomposition.factor(matrix);
        Matrix h = reduction.hessenberg();
        Matrix q = reduction.orthogonal();
        int iterations = 0;
        int activeEnd = n - 1;
        int previousActiveStart = -1;
        int previousActiveEnd = -1;
        int stagnationCount = 0;
        double previousSubdiagonal = Double.POSITIVE_INFINITY;

        while (activeEnd >= 0) {
            h = deflate(h, relativeTolerance);
            int blockStart = activeEnd;
            while (blockStart > 0 && h.get(blockStart, blockStart - 1) != 0.0) {
                blockStart--;
            }
            int blockSize = activeEnd - blockStart + 1;

            if (blockSize == 1) {
                activeEnd--;
                previousActiveStart = -1;
                previousActiveEnd = -1;
                stagnationCount = 0;
                previousSubdiagonal = Double.POSITIVE_INFINITY;
                continue;
            }

            Matrix active = submatrix(h, blockStart, activeEnd);
            RealSchurShift shift = RealSchurShift.fromTrailingBlock(active);
            if (blockSize == 2 && shift.hasComplexConjugatePair()) {
                // A real 2x2 block with a complex pair is already a valid
                // irreducible real Schur block.
                activeEnd = blockStart - 1;
                continue;
            }

            if (iterations >= maxIterations) {
                break;
            }

            double subdiagonal = Math.abs(active.get(blockSize - 1, blockSize - 2));
            if (blockStart != previousActiveStart || activeEnd != previousActiveEnd) {
                stagnationCount = 0;
                previousSubdiagonal = Double.POSITIVE_INFINITY;
            } else if (subdiagonal >= 0.9 * previousSubdiagonal) {
                stagnationCount++;
            } else {
                stagnationCount = 0;
            }

            Matrix localOrthogonal;
            boolean exceptionalShift = stagnationCount >= SchurExceptionalShift.STAGNATION_LIMIT;
            if (blockSize >= 3 && shift.hasComplexConjugatePair()) {
                if (exceptionalShift) {
                    double diagonal = active.get(blockSize - 1, blockSize - 1);
                    double trailingSubdiagonal = active.get(blockSize - 1, blockSize - 2);
                    double selectedShift = SchurExceptionalShift.realShift(diagonal, trailingSubdiagonal);
                    localOrthogonal = FrancisDoubleShiftQrStep.apply(active, selectedShift).orthogonal();
                } else {
                    localOrthogonal = FrancisDoubleShiftQrStep.apply(active).orthogonal();
                }
            } else {
                double bottomDiagonal = active.get(blockSize - 1, blockSize - 1);
                double selectedShift = exceptionalShift
                        ? SchurExceptionalShift.realShift(bottomDiagonal,
                                active.get(blockSize - 1, blockSize - 2))
                        : selectRealShift(shift, bottomDiagonal);
                localOrthogonal = HessenbergQrStep.singleShift(active, selectedShift).orthogonal();
            }
            if (exceptionalShift) {
                stagnationCount = 0;
            }
            previousActiveStart = blockStart;
            previousActiveEnd = activeEnd;
            previousSubdiagonal = subdiagonal;

            SchurSimilarityUpdate.Result updated =
                    SchurSimilarityUpdate.apply(h, q, blockStart, localOrthogonal);
            h = enforceHessenberg(updated.transformed());
            q = updated.orthogonal();
            iterations++;
        }

        h = deflate(h, relativeTolerance);
        boolean converged = isQuasiTriangular(h);
        double residual = reconstructionResidual(matrix, h, q);
        double orthogonality = orthogonalityError(q);
        return new Result(h, q, iterations, converged, residual, orthogonality);
    }

    private static double selectRealShift(RealSchurShift shift, double bottomDiagonal) {
        List<Eigenvalue> eigenvalues = shift.eigenvalues();
        Eigenvalue selected = null;
        double distance = Double.POSITIVE_INFINITY;
        for (Eigenvalue eigenvalue : eigenvalues) {
            if (eigenvalue.isReal()) {
                double candidateDistance = Math.abs(eigenvalue.real() - bottomDiagonal);
                if (candidateDistance < distance) {
                    selected = eigenvalue;
                    distance = candidateDistance;
                }
            }
        }
        if (selected == null) {
            throw new IllegalStateException("a real single shift requires a real trailing eigenvalue");
        }
        return selected.real();
    }

    private static Matrix deflate(Matrix matrix, double tolerance) {
        Matrix result = matrix;
        for (int index = 1; index < matrix.rows(); index++) {
            result = SchurDeflation.deflateIfNegligible(result, index, tolerance);
        }
        return result;
    }

    private static Matrix submatrix(Matrix matrix, int first, int last) {
        int size = last - first + 1;
        double[][] values = new double[size][size];
        for (int row = 0; row < size; row++) {
            for (int column = 0; column < size; column++) {
                values[row][column] = matrix.get(first + row, first + column);
            }
        }
        return Matrix.of(values);
    }

    private static Matrix embedOrthogonal(int size, int first, Matrix local) {
        double[][] values = Matrix.identity(size).toArray();
        for (int row = 0; row < local.rows(); row++) {
            for (int column = 0; column < local.columns(); column++) {
                values[first + row][first + column] = local.get(row, column);
            }
        }
        return Matrix.of(values);
    }

    private static Matrix enforceHessenberg(Matrix matrix) {
        double[][] values = matrix.toArray();
        for (int row = 2; row < values.length; row++) {
            for (int column = 0; column < row - 1; column++) {
                values[row][column] = 0.0;
            }
        }
        return Matrix.of(values);
    }

    private static boolean isQuasiTriangular(Matrix matrix) {
        for (int row = 2; row < matrix.rows(); row++) {
            for (int column = 0; column < row - 1; column++) {
                if (matrix.get(row, column) != 0.0) {
                    return false;
                }
            }
        }
        for (int row = 1; row < matrix.rows(); row++) {
            if (matrix.get(row, row - 1) != 0.0) {
                if (row > 1 && matrix.get(row - 1, row - 2) != 0.0) {
                    return false;
                }
                // Canonical real Schur form keeps irreducible 2x2 blocks
                // only for complex-conjugate eigenvalues. Real pairs must
                // continue through single-shift iteration until deflated.
                if (!hasComplexEigenvalues(matrix, row - 1)) {
                    return false;
                }
            }
        }
        return true;
    }

    private static boolean hasComplexEigenvalues(Matrix matrix, int first) {
        double a = matrix.get(first, first);
        double b = matrix.get(first, first + 1);
        double c = matrix.get(first + 1, first);
        double d = matrix.get(first + 1, first + 1);
        double scale = Math.max(Math.max(Math.abs(a), Math.abs(b)),
                Math.max(Math.abs(c), Math.abs(d)));
        if (scale == 0.0) {
            return false;
        }
        double as = a / scale;
        double bs = b / scale;
        double cs = c / scale;
        double ds = d / scale;
        double halfDifference = 0.5 * as - 0.5 * ds;
        return Math.fma(halfDifference, halfDifference, bs * cs) < 0.0;
    }

    private static double reconstructionResidual(Matrix original, Matrix schur, Matrix orthogonal) {
        Matrix reconstructed = orthogonal.multiply(schur).multiply(orthogonal.transpose());
        double norm = 0.0;
        for (int row = 0; row < original.rows(); row++) {
            for (int column = 0; column < original.columns(); column++) {
                norm = Math.hypot(norm,
                        original.get(row, column) - reconstructed.get(row, column));
            }
        }
        return norm;
    }

    private static double orthogonalityError(Matrix orthogonal) {
        int n = orthogonal.rows();
        double maximum = 0.0;
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                double dot = 0.0;
                for (int k = 0; k < n; k++) {
                    dot = Math.fma(orthogonal.get(k, row),
                            orthogonal.get(k, column), dot);
                }
                maximum = Math.max(maximum,
                        Math.abs(dot - (row == column ? 1.0 : 0.0)));
            }
        }
        return maximum;
    }

    /** Immutable decomposition and convergence diagnostics. */
    public record Result(
            Matrix schur,
            Matrix orthogonal,
            int iterations,
            boolean converged,
            double residualNorm,
            double orthogonalityError) {

        /**
         * Creates a result, including a partial result when {@code converged}
         * is false. Residual and orthogonality diagnostics describe the returned
         * factors in either case; they do not imply convergence of the Schur
         * iteration.
         */
        public Result {
            Objects.requireNonNull(schur, "schur");
            Objects.requireNonNull(orthogonal, "orthogonal");
            if (iterations < 0) {
                throw new IllegalArgumentException("iterations must be non-negative");
            }
            if (!Double.isFinite(residualNorm) || residualNorm < 0.0
                    || !Double.isFinite(orthogonalityError) || orthogonalityError < 0.0) {
                throw new IllegalArgumentException("decomposition diagnostics must be finite and non-negative");
            }
        }

        /**
         * Returns a validated real Schur form, or fails if iteration did not converge.
         * A small reconstruction residual alone is not a substitute for the
         * quasi-triangular convergence condition.
         */
        public RealSchurForm asSchurForm() {
            if (!converged) {
                throw new IllegalStateException("real Schur iteration did not converge");
            }
            return RealSchurForm.of(schur, orthogonal);
        }

        /** Returns eigenvalues when the iteration has converged. */
        public List<Eigenvalue> eigenvalues() {
            return asSchurForm().eigenvalues();
        }
    }
}
