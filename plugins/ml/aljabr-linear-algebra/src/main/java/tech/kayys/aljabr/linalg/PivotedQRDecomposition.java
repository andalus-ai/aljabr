package tech.kayys.aljabr.linalg;

import java.util.Arrays;
import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.StableNorm;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Rank-revealing Householder QR factorization with column pivoting.
 *
 * <p>The factorization is {@code A*P = Q*R}, where {@code P} reorders columns
 * according to {@link #permutation()}. Unlike {@link QRDecomposition}, this
 * factorization records an estimated numerical rank instead of rejecting a
 * rank-deficient input during factorization.</p>
 *
 * <p>This is a dense double-precision reference implementation. It recomputes
 * trailing column norms at each step for robustness; optimized norm downdates
 * can be introduced behind this contract later.</p>
 */
public final class PivotedQRDecomposition {
    private final double[][] qr;
    private final double[] tau;
    private final int[] permutation;
    private final int rows;
    private final int columns;
    private final int rank;
    private final double threshold;
    private final double largestDiscardedColumnNorm;

    private PivotedQRDecomposition(double[][] qr, double[] tau, int[] permutation,
                                   int rows, int columns, int rank, double threshold,
                                   double largestDiscardedColumnNorm) {
        this.qr = qr;
        this.tau = tau;
        this.permutation = permutation;
        this.rows = rows;
        this.columns = columns;
        this.rank = rank;
        this.threshold = threshold;
        this.largestDiscardedColumnNorm = largestDiscardedColumnNorm;
    }

    public static PivotedQRDecomposition factor(Matrix matrix) {
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    public static PivotedQRDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        int m = matrix.rows(), n = matrix.columns();
        if (m < n) throw new IllegalArgumentException("pivoted QR factorization requires rows >= columns");

        double[][] qr = matrix.toArray();
        double[] tau = new double[n];
        int[] permutation = new int[n];
        for (int j = 0; j < n; j++) permutation[j] = j;
        // Use the largest original column 2-norm as the relative rank scale.
        // This is a cheap column-space scale, not the spectral norm used by SVD.
        double threshold = tolerance.absolute() + tolerance.relative() * matrix.maxColumnNorm();
        int rank = 0;
        double largestDiscardedColumnNorm = 0.0;

        for (int k = 0; k < n; k++) {
            int pivot = k;
            double largestNorm = -1.0;
            for (int j = k; j < n; j++) {
                double norm = columnNorm(qr, k, m, j);
                if (norm > largestNorm) {
                    largestNorm = norm;
                    pivot = j;
                }
            }
            if (!Double.isFinite(largestNorm))
                throw new ArithmeticException("non-finite trailing column norm during pivoted QR at column " + k);
            if (largestNorm <= threshold) {
                largestDiscardedColumnNorm = largestNorm;
                break;
            }

            if (pivot != k) {
                for (int i = 0; i < m; i++) {
                    double value = qr[i][k];
                    qr[i][k] = qr[i][pivot];
                    qr[i][pivot] = value;
                }
                int value = permutation[k];
                permutation[k] = permutation[pivot];
                permutation[pivot] = value;
            }

            double norm = columnNorm(qr, k, m, k);
            double x0 = qr[k][k];
            double alpha = x0 >= 0.0 ? -norm : norm;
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
            rank++;
        }
        return new PivotedQRDecomposition(
                qr, tau, permutation, m, n, rank, threshold, largestDiscardedColumnNorm);
    }

    private static double columnNorm(double[][] values, int firstRow, int rows, int column) {
        StableNorm norm = new StableNorm();
        for (int i = firstRow; i < rows; i++) norm.add(values[i][column]);
        return norm.value();
    }

    /**
     * Returns the common numerical-rank view while preserving this algorithm's
     * column-norm-based threshold semantics.
     */
    /**
     * Returns a coherent snapshot of the shared rank and conditioning diagnostics.
     * Algorithm-specific diagnostics remain available on this decomposition.
     */
    public FactorizationDiagnostics diagnostics() {
        return new FactorizationDiagnostics(rankDiagnostics(), conditioning());
    }

    public NumericalRankDiagnostics rankDiagnostics() {
        return new NumericalRankDiagnostics(rank, columns, threshold);
    }

    /** Estimated numerical rank under the tolerance supplied to {@link #factor}. */
    public int rank() {
        return rank;
    }

    /**
     * Absolute trailing-column 2-norm cutoff used to stop pivot selection
     * and determine the estimated numerical rank.
     *
     * <p>The cutoff is {@code absoluteTolerance + relativeTolerance * max_j ||A[:,j]||2}.
     * This inexpensive scale differs from SVD's largest-singular-value scale,
     * so equal relative tolerances do not imply identical rank decisions for
     * every matrix. It is exposed so callers can interpret rank decisions.</p>
     */
    public double rankThreshold() {
        return threshold;
    }

    /**
     * Returns the largest trailing column 2-norm at the rank-stopping point.
     *
     * <p>This is zero when every column is retained. Otherwise it is the
     * largest remaining residual column norm when pivot selection stopped,
     * and therefore is less than or equal to {@link #rankThreshold()}.
     * It is a QR residual-column diagnostic, not a singular-value estimate.</p>
     */
    public double largestDiscardedColumnNorm() {
        return largestDiscardedColumnNorm;
    }

    /** Whether all columns are retained by the numerical-rank decision. */
    public boolean isFullColumnRank() {
        return rank == columns;
    }

    /** Dimension of the right null space under the factorization tolerance. */
    public int nullity() {
        return columns - rank;
    }

    public int rows() { return rows; }

    public int columns() { return columns; }

    /**
     * Returns the column permutation. Entry {@code permutation[j]} is the
     * original column now occupying factorization column {@code j}.
     */
    public int[] permutation() {
        return Arrays.copyOf(permutation, permutation.length);
    }

    /** Returns the upper-triangular factor in {@code A*P = Q*R}. */
    public Matrix r() {
        double[][] result = new double[columns][columns];
        for (int i = 0; i < columns; i++)
            for (int j = i; j < columns; j++) result[i][j] = qr[i][j];
        return Matrix.of(result);
    }

    /** Materializes a thin orthogonal factor using the stored reflectors. */
    public Matrix q() {
        double[][] q = new double[rows][columns];
        for (int i = 0; i < columns; i++) q[i][i] = 1.0;
        for (int k = rank - 1; k >= 0; k--) {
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

    /** Applies thin Q to a vector of length {@code columns}, without materializing Q. */
    public Vector applyQ(Vector vector) {
        Objects.requireNonNull(vector, "vector");
        if (vector.size() != columns)
            throw new IllegalArgumentException("vector size must equal matrix column count");
        double[] result = new double[rows];
        double[] input = vector.toArray();
        System.arraycopy(input, 0, result, 0, columns);
        for (int k = rank - 1; k >= 0; k--) applyReflector(result, k);
        return Vector.of(result);
    }

    /** Applies Q-transpose to a vector of length {@code rows}, without materializing Q. */
    public Vector applyQTranspose(Vector vector) {
        return Vector.of(Arrays.copyOf(applyQTransposeFull(vector), columns));
    }

    private double[] applyQTransposeFull(Vector vector) {
        Objects.requireNonNull(vector, "vector");
        if (vector.size() != rows)
            throw new IllegalArgumentException("vector size must equal matrix row count");
        double[] result = vector.toArray();
        for (int k = 0; k < rank; k++) applyReflector(result, k);
        return result;
    }

    private void applyReflector(double[] values, int k) {
        double dot = values[k];
        for (int i = k + 1; i < rows; i++) dot = Math.fma(qr[i][k], values[i], dot);
        dot *= tau[k];
        values[k] -= dot;
        for (int i = k + 1; i < rows; i++) values[i] = Math.fma(-qr[i][k], dot, values[i]);
    }

    /**
     * Solves full-column-rank least-squares problems for every column of B.
     * The stored Householder reflectors are applied directly to all right-hand
     * sides, and the column permutation is reversed in the returned solution.
     * Rank-deficient minimum-norm solutions are intentionally not implied.
     *
     * @param rightHandSides matrix B with one right-hand side per column
     * @return least-squares solution with {@code columns} rows
     */
    public Matrix solveLeastSquares(Matrix rightHandSides) {
        return solveLeastSquaresWithDiagnostics(rightHandSides).solution();
    }

    /**
     * Solves a full-column-rank least-squares problem for each right-hand-side
     * column and reports its residual norm independently.
     *
     * <p>The residual for column {@code j} is computed from entries
     * {@code columns..rows-1} of {@code Q^T*B[:,j]}, avoiding reconstruction
     * of A and materialization of Q. Rank-deficient systems are rejected.</p>
     */
    public LeastSquaresMatrixResult solveLeastSquaresWithDiagnostics(Matrix rightHandSides) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        if (rightHandSides.rows() != rows)
            throw new IllegalArgumentException("right-hand side row count must equal matrix row count");
        if (rank != columns)
            throw new SingularMatrixException("least-squares solve requires full column rank; estimated rank "
                    + rank + " of " + columns);

        double[][] transformed = rightHandSides.toArray();
        int rightHandSideCount = rightHandSides.columns();

        // Apply Q-transpose to all RHS columns without materializing Q.
        for (int k = 0; k < rank; k++) {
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

        // Solve R*X_pivoted = (Q^T*B)[0:columns, :] for every RHS.
        double[][] pivoted = new double[columns][rightHandSideCount];
        for (int row = columns - 1; row >= 0; row--) {
            for (int column = 0; column < rightHandSideCount; column++) {
                double value = transformed[row][column];
                for (int k = row + 1; k < columns; k++)
                    value = Math.fma(-qr[row][k], pivoted[k][column], value);
                pivoted[row][column] = value / qr[row][row];
            }
        }

        double[][] solution = new double[columns][rightHandSideCount];
        for (int pivotedColumn = 0; pivotedColumn < columns; pivotedColumn++)
            System.arraycopy(pivoted[pivotedColumn], 0,
                    solution[permutation[pivotedColumn]], 0, rightHandSideCount);

        double[] residualNorms = new double[rightHandSideCount];
        for (int column = 0; column < rightHandSideCount; column++) {
            StableNorm residualNorm = new StableNorm();
            for (int row = columns; row < rows; row++) residualNorm.add(transformed[row][column]);
            residualNorms[column] = residualNorm.value();
        }

        return new LeastSquaresMatrixResult(
                Matrix.of(solution), residualNorms, rank, diagonalConditionEstimate());
    }

    /**
     * Solves a full-column-rank least-squares problem and restores the original
     * variable order. Rank-deficient minimum-norm solutions are intentionally
     * not implied by this method.
     */
    public Vector solveLeastSquares(Vector rightHandSide) {
        return solveLeastSquaresWithDiagnostics(rightHandSide).solution();
    }

    /**
     * Solves a full-column-rank least-squares problem and reports diagnostics.
     * The residual is computed from the orthogonal complement of Q, without
     * reconstructing A or materializing Q. Rank-deficient systems are rejected;
     * this API does not claim to compute a minimum-norm solution.
     */
    public LeastSquaresResult solveLeastSquaresWithDiagnostics(Vector rightHandSide) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        if (rightHandSide.size() != rows)
            throw new IllegalArgumentException("right-hand side size must equal matrix row count");
        if (rank != columns)
            throw new SingularMatrixException("least-squares solve requires full column rank; estimated rank "
                    + rank + " of " + columns);

        double[] transformed = applyQTransposeFull(rightHandSide);
        double[] pivoted = new double[columns];
        for (int k = columns - 1; k >= 0; k--) {
            double value = transformed[k];
            for (int j = k + 1; j < columns; j++) value = Math.fma(-qr[k][j], pivoted[j], value);
            pivoted[k] = value / qr[k][k];
        }
        double[] solution = new double[columns];
        for (int j = 0; j < columns; j++) solution[permutation[j]] = pivoted[j];

        StableNorm residualNorm = new StableNorm();
        for (int i = columns; i < rows; i++) residualNorm.add(transformed[i]);
        return new LeastSquaresResult(Vector.of(solution), residualNorm.value(), rank, diagonalConditionEstimate());
    }

    /**
     * Largest absolute diagonal entry among the retained pivots.
     * Returns zero when the estimated rank is zero.
     */
    public double largestRetainedDiagonalMagnitude() {
        double largest = 0.0;
        for (int i = 0; i < rank; i++) {
            largest = Math.max(largest, Math.abs(qr[i][i]));
        }
        return largest;
    }

    /**
     * Smallest absolute diagonal entry among the retained pivots.
     * Returns zero when the estimated rank is zero.
     */
    public double smallestRetainedDiagonalMagnitude() {
        if (rank == 0) return 0.0;
        double smallest = Double.POSITIVE_INFINITY;
        for (int i = 0; i < rank; i++) {
            smallest = Math.min(smallest, Math.abs(qr[i][i]));
        }
        return smallest;
    }

    /**
     * Compares the largest discarded residual column norm with the smallest
     * retained pivot magnitude.
     *
     * <p>For a rank-deficient factorization this ratio is in [0, 1] under the
     * pivoted-QR stopping rule; values closer to one indicate a tighter
     * numerical-rank boundary. A full-column-rank factorization returns zero
     * because no columns were discarded. A zero-rank factorization returns
     * positive infinity because there is no retained pivot for comparison.
     * This is a QR rank-boundary indicator, not a singular-value ratio.</p>
     */
    public double discardedToRetainedPivotRatio() {
        if (rank == 0) return Double.POSITIVE_INFINITY;
        if (rank == columns) return 0.0;
        return largestDiscardedColumnNorm / smallestRetainedDiagonalMagnitude();
    }

    /**
     * Returns max(|R(i,i)|)/min(|R(i,i)|) over the estimated leading rank.
     *
     * <p>This is the spread of retained pivot magnitudes, not a condition
     * number or guaranteed bound for the condition number of A. Off-diagonal
     * entries of R also affect conditioning. Use it as a low-cost warning
     * signal alongside the residual and rank diagnostics. Zero-rank factors
     * return positive infinity; the ratio may also overflow for extreme
     * diagonal spreads.</p>
     */
    public ConditioningEstimate conditioning() {
        return ConditioningEstimate.triangularDiagonalSpread(diagonalConditionEstimate());
    }

    public double diagonalConditionEstimate() {
        if (rank == 0) return Double.POSITIVE_INFINITY;
        return largestRetainedDiagonalMagnitude() / smallestRetainedDiagonalMagnitude();
    }
}
