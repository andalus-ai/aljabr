package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.StableNorm;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Householder QR factorization for dense matrices with rows >= columns.
 * The factorization is A = Q*R, where Q is orthogonal and R is upper triangular.
 */
public final class QRDecomposition {
    private final double[][] qr;
    private final double[] tau;
    private final int rows;
    private final int columns;
    private final double threshold;

    private QRDecomposition(double[][] qr, double[] tau, int rows, int columns, double threshold) {
        this.qr = qr;
        this.tau = tau;
        this.rows = rows;
        this.columns = columns;
        this.threshold = threshold;
    }

    public static QRDecomposition factor(Matrix matrix) {
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    public static QRDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        int m = matrix.rows(), n = matrix.columns();
        if (m < n) throw new IllegalArgumentException("QR factorization requires rows >= columns");
        double[][] qr = matrix.toArray();
        double[] tau = new double[n];
        // Use the largest input column 2-norm, matching the scale of each
        // Householder pivot check.
        double threshold = tolerance.absolute() + tolerance.relative() * matrix.maxColumnNorm();

        for (int k = 0; k < n; k++) {
            StableNorm columnNorm = new StableNorm();
            for (int i = k; i < m; i++) columnNorm.add(qr[i][k]);
            double norm = columnNorm.value();
            if (!Double.isFinite(norm) || norm <= threshold)
                throw new SingularMatrixException("matrix is rank-deficient at QR column " + k);

            double x0 = qr[k][k];
            double alpha = x0 >= 0.0 ? -norm : norm;

            // Normalize before forming x0 - alpha: the unscaled subtraction
            // can overflow even when every input and the column norm are finite.
            double normalizedV0 = x0 / norm - alpha / norm;
            qr[k][k] = alpha;
            for (int i = k + 1; i < m; i++)
                qr[i][k] = (qr[i][k] / norm) / normalizedV0;
            tau[k] = 1.0 - x0 / alpha;

            for (int j = k + 1; j < n; j++) {
                double dot = qr[k][j];
                for (int i = k + 1; i < m; i++) dot = Math.fma(qr[i][k], qr[i][j], dot);
                dot *= tau[k];
                qr[k][j] -= dot;
                for (int i = k + 1; i < m; i++) qr[i][j] = Math.fma(-qr[i][k], dot, qr[i][j]);
            }
        }
        return new QRDecomposition(qr, tau, m, n, threshold);
    }

    /**
     * Returns the common numerical-rank view for this full-column-rank QR factorization.
     * The factorization succeeds only when every column is retained.
     */
    /**
     * Returns a coherent snapshot of the shared rank and conditioning diagnostics.
     * Algorithm-specific diagnostics remain available on this decomposition.
     */
    public FactorizationDiagnostics diagnostics() {
        return new FactorizationDiagnostics(rankDiagnostics(), conditioning());
    }

    public NumericalRankDiagnostics rankDiagnostics() {
        return new NumericalRankDiagnostics(columns, columns, threshold);
    }

    /**
     * Returns the absolute pivot threshold used during factorization.
     * A Householder pivot whose trailing column norm is at or below this
     * value is treated as numerically rank deficient.
     */
    public double rankThreshold() {
        return threshold;
    }

    /**
     * Largest absolute diagonal entry of the triangular factor R.
     *
     * <p>For non-pivoted QR this is a scale diagnostic, not a rank-revealing
     * pivot statistic.</p>
     */
    public double largestDiagonalMagnitude() {
        double largest = 0.0;
        for (int i = 0; i < columns; i++)
            largest = Math.max(largest, Math.abs(qr[i][i]));
        return largest;
    }

    /** Smallest absolute diagonal entry of the triangular factor R. */
    public double smallestDiagonalMagnitude() {
        double smallest = Double.POSITIVE_INFINITY;
        for (int i = 0; i < columns; i++)
            smallest = Math.min(smallest, Math.abs(qr[i][i]));
        return smallest;
    }

    /**
     * Returns {@code largestDiagonalMagnitude()/smallestDiagonalMagnitude()}.
     *
     * <p>This inexpensive diagonal-spread indicator is not a condition number
     * or a guaranteed bound for the spectral condition number of A: the
     * off-diagonal entries of R also affect conditioning. Use SVD when a
     * spectral condition number is required.</p>
     */
    public ConditioningEstimate conditioning() {
        return ConditioningEstimate.triangularDiagonalSpread(diagonalConditionEstimate());
    }

    public double diagonalConditionEstimate() {
        return largestDiagonalMagnitude() / smallestDiagonalMagnitude();
    }

    public Matrix r() {
        double[][] result = new double[columns][columns];
        for (int i = 0; i < columns; i++)
            for (int j = i; j < columns; j++) result[i][j] = qr[i][j];
        return Matrix.of(result);
    }

    /** Materializes the thin m-by-n Q matrix with orthonormal columns. */
    public Matrix q() {
        double[][] q = new double[rows][columns];
        for (int i = 0; i < columns; i++) q[i][i] = 1.0;
        for (int k = columns - 1; k >= 0; k--) {
            for (int j = 0; j < columns; j++) {
                double dot = q[k][j];
                for (int i = k + 1; i < rows; i++) dot = Math.fma(qr[i][k], q[i][j], dot);
                dot *= tau[k];
                q[k][j] -= dot;
                for (int i = k + 1; i < rows; i++) q[i][j] = Math.fma(-qr[i][k], dot, q[i][j]);
            }
        }
        return Matrix.of(q);
    }

    /**
     * Applies the thin orthogonal factor Q without materializing its matrix.
     * The input has length {@code columns}; the result has length {@code rows}.
     */
    public Vector applyQ(Vector vector) {
        Objects.requireNonNull(vector, "vector");
        if (vector.size() != columns)
            throw new IllegalArgumentException("vector size must equal matrix column count");
        double[] result = new double[rows];
        double[] input = vector.toArray();
        System.arraycopy(input, 0, result, 0, columns);
        // Q = H(0) H(1) ... H(n-1), so apply reflectors in reverse order.
        for (int k = columns - 1; k >= 0; k--) {
            double dot = result[k];
            for (int i = k + 1; i < rows; i++) dot = Math.fma(qr[i][k], result[i], dot);
            dot *= tau[k];
            result[k] -= dot;
            for (int i = k + 1; i < rows; i++) result[i] = Math.fma(-qr[i][k], dot, result[i]);
        }
        return Vector.of(result);
    }

    /**
     * Applies Q-transpose without materializing Q.
     * The input has length {@code rows}; the result has length {@code columns}.
     */
    public Vector applyQTranspose(Vector vector) {
        return Vector.of(java.util.Arrays.copyOf(applyQTransposeFull(vector), columns));
    }

    private double[] applyQTransposeFull(Vector vector) {
        Objects.requireNonNull(vector, "vector");
        if (vector.size() != rows)
            throw new IllegalArgumentException("vector size must equal matrix row count");
        double[] result = vector.toArray();
        // Q^T = H(n-1) ... H(1) H(0), so apply reflectors in forward order.
        for (int k = 0; k < columns; k++) {
            double dot = result[k];
            for (int i = k + 1; i < rows; i++) dot = Math.fma(qr[i][k], result[i], dot);
            dot *= tau[k];
            result[k] -= dot;
            for (int i = k + 1; i < rows; i++) result[i] = Math.fma(-qr[i][k], dot, result[i]);
        }
        return result;
    }

    /**
     * Solves full-column-rank least-squares problems for every column of B:
     * {@code min ||A*X-B||_F}. The stored Householder reflectors are applied
     * directly to all right-hand sides; Q is never materialized.
     *
     * @param rightHandSides matrix B with one right-hand side per column
     * @return the least-squares solution with {@code columns} rows
     */
    public Matrix solveLeastSquares(Matrix rightHandSides) {
        return solveLeastSquaresWithDiagnostics(rightHandSides).solution();
    }

    /**
     * Solves a full-column-rank least-squares problem for multiple right-hand
     * sides and reports residual norms and a QR diagonal-spread indicator.
     * The residuals are obtained from the orthogonal complement after applying
     * the stored Householder reflectors; Q is not materialized.
     */
    public LeastSquaresMatrixResult solveLeastSquaresWithDiagnostics(Matrix rightHandSides) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        if (rightHandSides.rows() != rows)
            throw new IllegalArgumentException("right-hand side row count must equal matrix row count");

        double[][] transformed = rightHandSides.toArray();
        int rightHandSideCount = rightHandSides.columns();

        // Apply Q^T = H(n-1)...H(1)H(0), in forward reflector order.
        for (int k = 0; k < columns; k++) {
            for (int column = 0; column < rightHandSideCount; column++) {
                double dot = transformed[k][column];
                for (int row = k + 1; row < rows; row++)
                    dot = Math.fma(qr[row][k], transformed[row][column], dot);
                dot *= tau[k];
                transformed[k][column] -= dot;
                for (int row = k + 1; row < rows; row++)
                    transformed[row][column] = Math.fma(
                            -qr[row][k], dot, transformed[row][column]);
            }
        }

        double[][] solution = new double[columns][rightHandSideCount];
        for (int row = columns - 1; row >= 0; row--) {
            if (Math.abs(qr[row][row]) <= threshold)
                throw new SingularMatrixException("matrix is rank-deficient at QR diagonal " + row);
            for (int column = 0; column < rightHandSideCount; column++) {
                double value = transformed[row][column];
                for (int k = row + 1; k < columns; k++)
                    value = Math.fma(-qr[row][k], solution[k][column], value);
                double solved = value / qr[row][row];
                requireFiniteSolution(solved, row, column);
                solution[row][column] = solved;
            }
        }

        double[] residualNorms = new double[rightHandSideCount];
        for (int column = 0; column < rightHandSideCount; column++) {
            StableNorm residualNorm = new StableNorm();
            for (int row = columns; row < rows; row++) residualNorm.add(transformed[row][column]);
            residualNorms[column] = residualNorm.value();
        }
        return new LeastSquaresMatrixResult(
                Matrix.of(solution), residualNorms, columns, diagonalConditionEstimate());
    }

    /** Solves the full-column-rank least-squares problem min ||A*x-b||_2. */
    public Vector solveLeastSquares(Vector rightHandSide) {
        return solveLeastSquaresWithDiagnostics(rightHandSide).solution();
    }

    /**
     * Solves a full-column-rank least-squares problem and reports its residual
     * norm, numerical rank, and QR diagonal-spread indicator.
     */
    public LeastSquaresResult solveLeastSquaresWithDiagnostics(Vector rightHandSide) {
        double[] transformed = applyQTransposeFull(rightHandSide);
        double[] solution = new double[columns];
        for (int k = columns - 1; k >= 0; k--) {
            if (Math.abs(qr[k][k]) <= threshold)
                throw new SingularMatrixException("matrix is rank-deficient at QR diagonal " + k);
            double value = transformed[k];
            for (int j = k + 1; j < columns; j++)
                value = Math.fma(-qr[k][j], solution[j], value);
            double solved = value / qr[k][k];
            requireFiniteSolution(solved, k);
            solution[k] = solved;
        }
        StableNorm residualNorm = new StableNorm();
        for (int row = columns; row < rows; row++) residualNorm.add(transformed[row]);
        return new LeastSquaresResult(
                Vector.of(solution), residualNorm.value(), columns, diagonalConditionEstimate());
    }

    private static void requireFiniteSolution(double value, int row) {
        if (!Double.isFinite(value))
            throw new ArithmeticException("QR least-squares solution is non-finite at row " + row);
    }

    private static void requireFiniteSolution(double value, int row, int rightHandSideColumn) {
        if (!Double.isFinite(value))
            throw new ArithmeticException("QR least-squares solution is non-finite at row " + row
                    + ", right-hand-side column " + rightHandSideColumn);
    }
}
