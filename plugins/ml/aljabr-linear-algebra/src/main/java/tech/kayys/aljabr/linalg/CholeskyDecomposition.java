package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/** Cholesky factorization A = L*L^T for symmetric positive-definite matrices. */
public final class CholeskyDecomposition {
    private final Matrix lower;

    private CholeskyDecomposition(Matrix lower) { this.lower = lower; }

    private static void requireFinite(double value, String operation) {
        if (!Double.isFinite(value)) {
            throw new ArithmeticException(operation
                    + " produced a non-finite value; the result is not representable in double precision");
        }
    }

    public static CholeskyDecomposition factor(Matrix matrix) {
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    public static CholeskyDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        if (matrix.rows() != matrix.columns())
            throw new IllegalArgumentException("Cholesky factorization requires a square matrix");
        int n = matrix.rows();
        double[][] l = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                if (!tolerance.isClose(matrix.get(i, j), matrix.get(j, i)))
                    throw new IllegalArgumentException("matrix must be symmetric within the configured tolerance");
                double sum = matrix.get(i, j);
                for (int k = 0; k < j; k++) sum = Math.fma(-l[i][k], l[j][k], sum);
                if (i == j) {
                    if (!Double.isFinite(sum) || sum <= 0.0)
                        throw new SingularMatrixException("matrix is not positive definite at diagonal " + i);
                    l[i][j] = Math.sqrt(sum);
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
        return new CholeskyDecomposition(Matrix.of(l));
    }

    /** Returns the lower-triangular factor L. */
    public Matrix lower() { return lower; }

    /** Returns the order of the factored matrix. */
    public int size() { return lower.rows(); }

    /** Returns {@code L*L^T}, the symmetric positive-definite matrix this factorization represents. */
    public Matrix reconstruct() { return lower.multiply(lower.transpose()); }

    /**
     * Returns the explicit inverse by solving {@code A*X=I}.
     *
     * <p>Prefer {@link #solve(Matrix)} or {@link #solve(Vector)} when the
     * inverse is only applied to data: it is cheaper and avoids amplifying
     * round-off. The result is symmetric up to round-off.</p>
     */
    public Matrix inverse() { return solve(Matrix.identity(size())); }

    /**
     * Returns the factorization of {@code A + x*x^T} in {@code O(n^2)} work,
     * without refactoring. The sum of a positive-definite matrix and a
     * positive semidefinite rank-one term is always positive definite, so
     * this operation cannot fail for mathematical reasons.
     *
     * @param vector the update vector {@code x}; its size must equal {@link #size()}
     * @return a new factorization; this instance is unchanged
     */
    public CholeskyDecomposition rankOneUpdate(Vector vector) {
        return rankOneModify(vector, true);
    }

    /**
     * Returns the factorization of {@code A - x*x^T} in {@code O(n^2)} work.
     *
     * @param vector the downdate vector {@code x}; its size must equal {@link #size()}
     * @return a new factorization; this instance is unchanged
     * @throws SingularMatrixException if {@code A - x*x^T} is not positive definite
     *         (numerically: a pivot became non-positive or non-finite)
     */
    public CholeskyDecomposition rankOneDowndate(Vector vector) {
        return rankOneModify(vector, false);
    }

    private CholeskyDecomposition rankOneModify(Vector vector, boolean update) {
        Objects.requireNonNull(vector, "vector");
        int n = size();
        if (vector.size() != n)
            throw new IllegalArgumentException("update vector size must equal matrix size");

        double[][] l = lower.toArray();
        double[] x = vector.toArray();
        for (int k = 0; k < n; k++) {
            double diagonal = l[k][k];
            double r;
            if (update) {
                r = Math.hypot(diagonal, x[k]);
            } else {
                // (d - x)(d + x) avoids the cancellation in d*d - x*x.
                double square = (diagonal - x[k]) * (diagonal + x[k]);
                if (!Double.isFinite(square) || square <= 0.0)
                    throw new SingularMatrixException(
                            "downdated matrix is not positive definite at diagonal " + k);
                r = Math.sqrt(square);
            }
            double c = r / diagonal;
            double s = x[k] / diagonal;
            l[k][k] = r;
            for (int i = k + 1; i < n; i++) {
                l[i][k] = ((update ? l[i][k] + s * x[i] : l[i][k] - s * x[i])) / c;
                x[i] = c * x[i] - s * l[i][k];
            }
        }
        return new CholeskyDecomposition(Matrix.of(l));
    }

    /**
     * Returns the determinant of the factored matrix. The result may be
     * positive infinity or zero when outside the representable double range;
     * use {@link #logDeterminant()} when that distinction matters.
     */
    public double determinant() {
        return Math.exp(logDeterminant());
    }

    /**
     * Returns {@code log(det(A))} as twice the sum of the logarithms of the
     * positive diagonal entries of L, avoiding intermediate product overflow
     * and underflow.
     */
    public double logDeterminant() {
        double sum = 0.0;
        double compensation = 0.0;
        for (int i = 0; i < lower.rows(); i++) {
            double term = 2.0 * Math.log(lower.get(i, i));
            double adjusted = term - compensation;
            double next = sum + adjusted;
            compensation = (next - sum) - adjusted;
            sum = next;
        }
        return sum;
    }

    /**
     * Solves {@code A*X=B} for all columns of {@code B} using this factorization.
     * Each right-hand side is solved independently while reusing the same
     * triangular factors and working storage.
     *
     * @param rightHandSides matrix whose rows equal the factored matrix size
     * @return solution matrix with the same shape as {@code rightHandSides}
     */
    public Matrix solve(Matrix rightHandSides) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        int n = lower.rows();
        if (rightHandSides.rows() != n)
            throw new IllegalArgumentException("right-hand side row count must equal matrix size");

        int columns = rightHandSides.columns();
        double[][] solution = rightHandSides.toArray();

        // Forward substitution: L*Y=B.
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < columns; column++) {
                double value = solution[row][column];
                for (int k = 0; k < row; k++)
                    value = Math.fma(-lower.get(row, k), solution[k][column], value);
                value /= lower.get(row, row);
                requireFinite(value, "Cholesky forward solve at (" + row + ", " + column + ")");
                solution[row][column] = value;
            }
        }

        // Back substitution: L^T*X=Y.
        for (int row = n - 1; row >= 0; row--) {
            for (int column = 0; column < columns; column++) {
                double value = solution[row][column];
                for (int k = row + 1; k < n; k++)
                    value = Math.fma(-lower.get(k, row), solution[k][column], value);
                value /= lower.get(row, row);
                requireFinite(value, "Cholesky backward solve at (" + row + ", " + column + ")");
                solution[row][column] = value;
            }
        }
        return Matrix.of(solution);
    }

    /** Solves A*x=b using forward and backward substitution. */
    public Vector solve(Vector rightHandSide) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        int n = lower.rows();
        if (rightHandSide.size() != n)
            throw new IllegalArgumentException("right-hand side size must equal matrix size");
        double[] x = rightHandSide.toArray();
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < i; j++) x[i] = Math.fma(-lower.get(i, j), x[j], x[i]);
            x[i] /= lower.get(i, i);
            requireFinite(x[i], "Cholesky forward solve at index " + i);
        }
        for (int i = n - 1; i >= 0; i--) {
            for (int j = i + 1; j < n; j++) x[i] = Math.fma(-lower.get(j, i), x[j], x[i]);
            x[i] /= lower.get(i, i);
            requireFinite(x[i], "Cholesky backward solve at index " + i);
        }
        return Vector.of(x);
    }
}
