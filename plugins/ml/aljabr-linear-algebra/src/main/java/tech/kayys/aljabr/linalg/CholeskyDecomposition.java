package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/** Cholesky factorization A = L*L^T for symmetric positive-definite matrices. */
public final class CholeskyDecomposition {
    private final Matrix lower;

    private CholeskyDecomposition(Matrix lower) { this.lower = lower; }

    public static CholeskyDecomposition factor(Matrix matrix) {
<<<<<<< HEAD
        return factor(matrix, NumericalPrecision.FLOAT64.defaultTolerance());
=======
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    public static CholeskyDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        if (matrix.rows() != matrix.columns())
            throw new IllegalArgumentException("Cholesky factorization requires a square matrix");
        int n = matrix.rows();
        double[][] l = new double[n][n];
        double symmetryThreshold = tolerance.absolute() + matrix.scaledNormInfinity(tolerance.relative());

        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                if (Math.abs(matrix.get(i, j) - matrix.get(j, i)) > symmetryThreshold)
                    throw new IllegalArgumentException("matrix must be symmetric within the configured tolerance");
                double sum = matrix.get(i, j);
                for (int k = 0; k < j; k++) sum = Math.fma(-l[i][k], l[j][k], sum);
                if (i == j) {
<<<<<<< HEAD
                    if (!Double.isFinite(sum) || sum <= symmetryThreshold)
=======
                    if (!Double.isFinite(sum) || sum <= 0.0)
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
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
                solution[row][column] = value / lower.get(row, row);
            }
        }

        // Back substitution: L^T*X=Y.
        for (int row = n - 1; row >= 0; row--) {
            for (int column = 0; column < columns; column++) {
                double value = solution[row][column];
                for (int k = row + 1; k < n; k++)
                    value = Math.fma(-lower.get(k, row), solution[k][column], value);
                solution[row][column] = value / lower.get(row, row);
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
        }
        for (int i = n - 1; i >= 0; i--) {
            for (int j = i + 1; j < n; j++) x[i] = Math.fma(-lower.get(j, i), x[j], x[i]);
            x[i] /= lower.get(i, i);
        }
        return Vector.of(x);
    }
}
