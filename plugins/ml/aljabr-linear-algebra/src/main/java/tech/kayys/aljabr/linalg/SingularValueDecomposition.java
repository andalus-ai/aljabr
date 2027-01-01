package tech.kayys.aljabr.linalg;

import java.util.Arrays;
import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.StableNorm;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Thin singular value decomposition using a one-sided Jacobi CPU algorithm.
 * Returns A = U * diag(s) * V^T with descending, non-negative singular values.
 *
 * <p>Convergence is measured by the maximum normalized correlation between
 * distinct working columns. The stopping threshold is dimensionless and uses
 * the relative component of the supplied tolerance (with a machine-safe
 * minimum); the absolute component remains reserved for numerical-rank
 * decisions. The implementation performs at most 100 Jacobi sweeps. If that
 * budget is exhausted, {@link #factor(Matrix, Tolerance)} throws an
 * {@link ArithmeticException} containing the final correlation and threshold;
 * it never returns factors that have not met the convergence criterion.</p>
 */
public final class SingularValueDecomposition {
    private static final int MAX_SWEEPS = 100;

    private final Matrix u;
    private final Matrix v;
    private final double[] singularValues;
    private final double rankThreshold;
    private final Matrix originalMatrix;
    private final int sweeps;
    private final double finalMaxCorrelation;
    private final double convergenceTolerance;

    private SingularValueDecomposition(Matrix u, double[] singularValues, Matrix v, double rankThreshold,
            Matrix originalMatrix, int sweeps, double finalMaxCorrelation, double convergenceTolerance) {
        this.u = u;
        this.v = v;
        this.singularValues = singularValues;
        this.rankThreshold = rankThreshold;
        this.originalMatrix = originalMatrix;
        this.sweeps = sweeps;
        this.finalMaxCorrelation = finalMaxCorrelation;
        this.convergenceTolerance = convergenceTolerance;
    }

    public static SingularValueDecomposition factor(Matrix matrix) {
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    /**
     * Factors {@code matrix} using the supplied rank and convergence precision.
     *
     * @throws ArithmeticException if Jacobi iteration does not converge within
     *         its sweep budget or a required singular value is not representable
     */
    public static SingularValueDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        // Validate before transposing wide matrices so diagnostics always
        // report coordinates in the caller's original matrix orientation.
        for (int row = 0; row < matrix.rows(); row++) {
            for (int column = 0; column < matrix.columns(); column++) {
                double value = matrix.get(row, column);
                if (!Double.isFinite(value)) {
                    throw new IllegalArgumentException(
                            "matrix entries must be finite; found " + value + " at (" + row + ", " + column + ")");
                }
            }
        }
        int m = matrix.rows(), n = matrix.columns();
        if (m >= n) return factorTall(matrix, tolerance);

        SingularValueDecomposition transposed = factorTall(matrix.transpose(), tolerance);
        return new SingularValueDecomposition(
                transposed.v, transposed.singularValues, transposed.u, transposed.rankThreshold, matrix,
                transposed.sweeps, transposed.finalMaxCorrelation, transposed.convergenceTolerance);
    }

    private static SingularValueDecomposition factorTall(Matrix matrix, Tolerance tolerance) {
        int m = matrix.rows(), n = matrix.columns();
        double[][] b = matrix.toArray();
        // Normalize the input before forming column dot products. The Jacobi
        // rotations are scale invariant, while the unscaled squares can
        // overflow or underflow for otherwise finite input matrices.
        double inputScale = 0.0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double value = b[i][j];
                if (!Double.isFinite(value)) {
                    throw new IllegalArgumentException(
                            "matrix entries must be finite; found " + value + " at (" + i + ", " + j + ")");
                }
                inputScale = Math.max(inputScale, Math.abs(value));
            }
        }
        // Store working columns contiguously (bCols[col][row], vCols[col][row])
        // so inner dot products and Givens rotations stream sequentially through
        // cache lines and auto-vectorize cleanly.
        double[][] bCols = new double[n][m];
        if (inputScale > 0.0) {
            for (int i = 0; i < m; i++) {
                double[] row = b[i];
                for (int j = 0; j < n; j++) bCols[j][i] = row[j] / inputScale;
            }
        }

        double[][] vCols = new double[n][n];
        for (int i = 0; i < n; i++) vCols[i][i] = 1.0;

        double[] colNormSq = new double[n];
        double correlationTolerance = Math.max(1.0e-15, tolerance.relative());
        boolean converged = n < 2;
        double finalMaxCorrelation = 0.0;
        int completedSweeps = 0;
        for (int sweep = 0; sweep < MAX_SWEEPS && !converged; sweep++) {
            // Sort columns by descending squared norm at the start of each sweep
            // (de Rijk-style ordering). Because bCols is scaled by inputScale,
            // every entry has magnitude <= 1 so normSq <= m cannot overflow.
            // Swapping column references is zero-copy and roughly halves sweep
            // counts for graded and ill-conditioned spectra.
            sortColumnsByDescendingNorm(bCols, vCols, colNormSq, m, n);

            boolean rotated = false;
            double maxCorrelation = 0.0;
            for (int p = 0; p < n - 1; p++) {
                double[] bpCol = bCols[p];
                double[] vpCol = vCols[p];
                for (int q = p + 1; q < n; q++) {
                    double[] bqCol = bCols[q];
                    double alpha = 0.0, beta = 0.0, gamma = 0.0;
                    for (int i = 0; i < m; i++) {
                        double bp = bpCol[i];
                        double bq = bqCol[i];
                        alpha = Math.fma(bp, bp, alpha);
                        beta = Math.fma(bq, bq, beta);
                        gamma = Math.fma(bp, bq, gamma);
                    }
                    if (alpha == 0.0 || beta == 0.0) continue;

                    // Divide sequentially: forming sqrt(alpha) * sqrt(beta)
                    // can underflow even though both column norms are usable.
                    double correlation = Math.abs(gamma) / Math.sqrt(alpha) / Math.sqrt(beta);
                    maxCorrelation = Math.max(maxCorrelation, correlation);
                    if (correlation <= correlationTolerance) continue;

                    double difference = beta - alpha;
                    double zeta = difference / (2.0 * gamma);
                    // The usual Jacobi expression can overflow for nearly
                    // orthogonal columns. In that regime t ~= gamma/(beta-alpha).
                    double t;
                    if (!Double.isFinite(zeta) || Math.abs(zeta) > 1.0e150) {
                        t = gamma / difference;
                    } else {
                        t = Math.copySign(1.0, zeta)
                                / (Math.abs(zeta) + Math.hypot(1.0, zeta));
                    }
                    double c = 1.0 / Math.hypot(1.0, t);
                    double s = c * t;
                    rotateContiguousColumns(bpCol, bqCol, c, s);
                    rotateContiguousColumns(vpCol, vCols[q], c, s);
                    rotated = true;
                }
            }
            completedSweeps = sweep + 1;
            finalMaxCorrelation = maxCorrelation;
            converged = !rotated;
        }
        if (!converged) {
            throw new ArithmeticException("Jacobi SVD did not converge after " + completedSweeps
                    + " sweeps (maximum normalized column correlation="
                    + finalMaxCorrelation + ", tolerance=" + correlationTolerance + ")");
        }

        double[] norms = new double[n];
        for (int j = 0; j < n; j++) {
            StableNorm norm = new StableNorm();
            for (double value : bCols[j]) norm.add(value);
            norms[j] = norm.value();
        }

        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (left, right) -> Double.compare(norms[right], norms[left]));

        double[] singularValues = new double[n];
        double[][] u = new double[m][n];
        double[][] sortedV = new double[n][n];
        double largestSigma = norms[order[0]] * inputScale;
        if (!Double.isFinite(largestSigma))
            throw new ArithmeticException("singular value is outside the finite double range");
        double threshold = tolerance.absolute() + tolerance.relative() * largestSigma;
        // Use a machine-precision threshold for vector completion, not the
        // user rank tolerance: factorization must still reconstruct directions
        // that the caller merely chooses to exclude from numerical rank.
        double normalizedCompletionThreshold = 64.0 * Math.ulp(1.0)
                * Math.max(m, n) * norms[order[0]];
        for (int j = 0; j < n; j++) {
            int source = order[j];
            double normalizedSigma = norms[source];
            double sigma = normalizedSigma * inputScale;
            if (!Double.isFinite(sigma))
                throw new ArithmeticException("singular value is outside the finite double range");
            singularValues[j] = sigma;
            double[] vSource = vCols[source];
            for (int i = 0; i < n; i++) sortedV[i][j] = vSource[i];
            // B was divided by inputScale, so its column norm is
            // normalizedSigma. Divide by that same normalized quantity to
            // obtain a unit left singular vector. Using the rescaled sigma
            // here incorrectly scales U by 1/inputScale.
            if (normalizedSigma > normalizedCompletionThreshold && normalizedSigma > 0.0) {
                double[] bSource = bCols[source];
                for (int i = 0; i < m; i++) u[i][j] = bSource[i] / normalizedSigma;
            } else {
                completeOrthonormalColumn(u, j);
            }
        }
        return new SingularValueDecomposition(
                Matrix.fromOwnedArray(u), singularValues, Matrix.fromOwnedArray(sortedV), threshold, matrix,
                completedSweeps, finalMaxCorrelation, correlationTolerance);
    }

    /**
     * Completes a zero-singular-value column so the thin left factor remains
     * orthonormal even when the input matrix is rank deficient.
     */
    private static void completeOrthonormalColumn(double[][] u, int column) {
        int rows = u.length;
        // Start from the canonical basis direction with the smallest squared
        // projection onto the existing orthonormal columns. By averaging, at
        // least one row has residual norm squared >= 1 - column / rows, so
        // orthogonalization succeeds on the first attempt for full-rank spans.
        int bestBasis = 0;
        double minProjectionSq = Double.POSITIVE_INFINITY;
        for (int row = 0; row < rows; row++) {
            double projectionSq = 0.0;
            double[] uRow = u[row];
            for (int previous = 0; previous < column; previous++) {
                double val = uRow[previous];
                projectionSq = Math.fma(val, val, projectionSq);
            }
            if (projectionSq < minProjectionSq) {
                minProjectionSq = projectionSq;
                bestBasis = row;
            }
        }

        // Reuse one candidate vector across basis attempts. Completion is
        // uncommon, but allocating a fresh row-sized array for every rejected
        // basis direction creates avoidable garbage for rank-deficient input.
        double[] candidate = new double[rows];
        for (int attempt = 0; attempt < rows; attempt++) {
            int basis = (bestBasis + attempt) % rows;
            Arrays.fill(candidate, 0.0);
            candidate[basis] = 1.0;
            // Re-orthogonalize twice (modified Gram-Schmidt) to limit loss
            // of orthogonality when many basis directions have already been
            // accepted.
            for (int pass = 0; pass < 2; pass++) {
                for (int previous = 0; previous < column; previous++) {
                    double projection = 0.0;
                    for (int row = 0; row < rows; row++)
                        projection = Math.fma(u[row][previous], candidate[row], projection);
                    for (int row = 0; row < rows; row++)
                        candidate[row] = Math.fma(-projection, u[row][previous], candidate[row]);
                }
            }
            StableNorm candidateNorm = new StableNorm();
            for (double value : candidate) candidateNorm.add(value);
            double norm = candidateNorm.value();
            if (norm > 1.0e-12) {
                for (int row = 0; row < rows; row++) u[row][column] = candidate[row] / norm;
                return;
            }
        }
        throw new ArithmeticException("unable to complete orthonormal left singular vectors");
    }
    private static void sortColumnsByDescendingNorm(
            double[][] bCols, double[][] vCols, double[] colNormSq, int m, int n) {
        for (int j = 0; j < n; j++) {
            double[] col = bCols[j];
            double sum = 0.0;
            for (int i = 0; i < m; i++) {
                double val = col[i];
                sum = Math.fma(val, val, sum);
            }
            colNormSq[j] = sum;
        }
        for (int i = 0; i < n - 1; i++) {
            int best = i;
            double bestNorm = colNormSq[i];
            for (int j = i + 1; j < n; j++) {
                if (colNormSq[j] > bestNorm) {
                    bestNorm = colNormSq[j];
                    best = j;
                }
            }
            if (best != i) {
                double[] tmpB = bCols[i];
                bCols[i] = bCols[best];
                bCols[best] = tmpB;
                double[] tmpV = vCols[i];
                vCols[i] = vCols[best];
                vCols[best] = tmpV;
                double tmpN = colNormSq[i];
                colNormSq[i] = colNormSq[best];
                colNormSq[best] = tmpN;
            }
        }
    }

    private static void rotateContiguousColumns(double[] colP, double[] colQ, double c, double s) {
        for (int i = 0; i < colP.length; i++) {
            double x = colP[i];
            double y = colQ[i];
            // FMA performs each two-term rotation with one final rounding,
            // reducing cancellation when singular directions are clustered.
            colP[i] = Math.fma(-s, y, c * x);
            colQ[i] = Math.fma(s, x, c * y);
        }
    }

    /**
     * Number of Jacobi sweeps completed by the factorization. A sweep is one
     * pass over all column pairs; matrices with fewer than two columns require
     * no sweeps.
     */
    public int sweeps() {
        return sweeps;
    }

    /**
     * Maximum normalized column correlation measured during the final sweep.
     * A converged decomposition reports a value no greater than
     * {@link #convergenceTolerance()}.
     */
    public double finalMaxCorrelation() {
        return finalMaxCorrelation;
    }

    /** Correlation threshold used by the Jacobi convergence test. */
    public double convergenceTolerance() {
        return convergenceTolerance;
    }

    /** Thin left singular vectors, with shape m-by-min(m,n). */
    public Matrix u() { return u; }

    /** Thin right singular vectors, with shape n-by-min(m,n). */
    public Matrix v() { return v; }

    public double[] singularValues() { return singularValues.clone(); }

    /**
     * Returns the common numerical-rank view while preserving this algorithm's
     * singular-value-based threshold semantics.
     */
    /**
     * Returns a coherent snapshot of the shared rank and conditioning diagnostics.
     * Algorithm-specific diagnostics remain available on this decomposition.
     */
    public FactorizationDiagnostics diagnostics() {
        return new FactorizationDiagnostics(rankDiagnostics(), conditioning());
    }

    public NumericalRankDiagnostics rankDiagnostics() {
        return new NumericalRankDiagnostics(rank(), originalMatrix.columns(), rankThreshold);
    }

    /** Numerical rank under the tolerance supplied to factor(). */
    public int rank() {
        int rank = 0;
        for (double value : singularValues) if (value > rankThreshold) rank++;
        return rank;
    }

    /**
     * Absolute singular-value cutoff used to determine numerical rank and
     * which directions are retained by the pseudoinverse.
     */
    public double rankThreshold() {
        return rankThreshold;
    }

    /** Whether every singular direction in the thin decomposition is retained. */
    public boolean isFullRank() {
        return rank() == singularValues.length;
    }

    /**
     * Largest singular value retained by the decomposition tolerance.
     * Returns zero when numerical rank is zero.
     */
    public double largestRetainedSingularValue() {
        return rank() == 0 ? 0.0 : singularValues[0];
    }

    /**
     * Smallest singular value retained by the decomposition tolerance.
     * Returns zero when numerical rank is zero.
     */
    public double smallestRetainedSingularValue() {
        int numericalRank = rank();
        return numericalRank == 0 ? 0.0 : singularValues[numericalRank - 1];
    }

    /**
     * Spectral condition number of the original rectangular matrix.
     * Returns positive infinity when the matrix is numerically rank deficient.
     */
    public ConditioningEstimate conditioning() {
        return ConditioningEstimate.retainedSingularSpectrum(effectiveConditionNumber());
    }

    public double conditionNumber() {
        if (!isFullRank()) return Double.POSITIVE_INFINITY;
        return largestRetainedSingularValue() / smallestRetainedSingularValue();
    }

    /**
     * Spectral condition number restricted to singular directions retained by
     * the decomposition tolerance. Returns positive infinity when numerical
     * rank is zero; otherwise it is the ratio of the largest and smallest
     * retained singular values.
     */
    public double effectiveConditionNumber() {
        if (rank() == 0) return Double.POSITIVE_INFINITY;
        return largestRetainedSingularValue() / smallestRetainedSingularValue();
    }

    /** Dimension of the right null space under the decomposition tolerance. */
    public int nullity() {
        return originalMatrix.columns() - rank();
    }

    /**
     * Materializes the tolerance-truncated Moore-Penrose pseudoinverse.
     *
     * <p>The returned matrix has shape {@code columns(A)-by-rows(A)} and is
     * formed as {@code V * Sigma+ * U^T}. Singular directions at or below
     * {@link #rankThreshold()} are omitted. Prefer {@link #solve(Matrix)} when
     * applying the pseudoinverse to only a small number of right-hand sides,
     * since this method allocates the full inverse matrix.</p>
     *
     * @return the Moore-Penrose pseudoinverse of the factored matrix
     * @throws ArithmeticException if a retained reciprocal or result is outside
     *         the finite {@code double} range
     */
    public Matrix pseudoInverse() {
        int rows = originalMatrix.columns();
        int columns = originalMatrix.rows();
        double[][] inverse = new double[rows][columns];
        for (int component = 0; component < singularValues.length; component++) {
            double sigma = singularValues[component];
            if (sigma <= rankThreshold) continue;
            double reciprocal = 1.0 / sigma;
            if (!Double.isFinite(reciprocal)) {
                throw new ArithmeticException("pseudoinverse singular value reciprocal is outside the finite double range");
            }
            for (int row = 0; row < rows; row++) {
                double scaledRightVector = v.get(row, component) * reciprocal;
                for (int column = 0; column < columns; column++) {
                    inverse[row][column] = Math.fma(
                            scaledRightVector, u.get(column, component), inverse[row][column]);
                }
            }
        }
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                if (!Double.isFinite(inverse[row][column])) {
                    throw new ArithmeticException("pseudoinverse entry is outside the finite double range at ("
                            + row + ", " + column + ")");
                }
            }
        }
        return Matrix.of(inverse);
    }

    /**
     * Solves {@code A*X ~= B} using the tolerance-truncated Moore-Penrose
     * pseudoinverse. Rank-deficient systems are supported and produce
     * minimum-Euclidean-norm solutions independently for each RHS column.
     */
    public Matrix solve(Matrix rightHandSides) {
        return solveWithDiagnostics(rightHandSides).solution();
    }

    /**
     * Solves multiple right-hand sides and reports each residual norm,
     * numerical rank, and the retained-spectrum condition estimate.
     */
    public SvdLeastSquaresMatrixResult solveWithDiagnostics(Matrix rightHandSides) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        if (rightHandSides.rows() != originalMatrix.rows())
            throw new IllegalArgumentException("right-hand-side rows must equal original matrix row count");

        int variables = originalMatrix.columns();
        int rhsCount = rightHandSides.columns();
        double[][] solution = new double[variables][rhsCount];
        for (int j = 0; j < singularValues.length; j++) {
            double sigma = singularValues[j];
            if (sigma <= rankThreshold) continue;
            for (int rhs = 0; rhs < rhsCount; rhs++) {
                double projection = 0.0;
                for (int row = 0; row < u.rows(); row++)
                    projection = Math.fma(u.get(row, j), rightHandSides.get(row, rhs), projection);
                double coefficient = projection / sigma;
                for (int row = 0; row < variables; row++)
                    solution[row][rhs] = Math.fma(v.get(row, j), coefficient, solution[row][rhs]);
            }
        }

        Matrix solutionMatrix = Matrix.of(solution);
        Matrix residual = originalMatrix.multiply(solutionMatrix).subtract(rightHandSides);
        double[] residualNorms = new double[rhsCount];
        for (int column = 0; column < rhsCount; column++) {
            StableNorm norm = new StableNorm();
            for (int row = 0; row < residual.rows(); row++) norm.add(residual.get(row, column));
            residualNorms[column] = norm.value();
        }

        int numericalRank = rank();
        return new SvdLeastSquaresMatrixResult(solutionMatrix, residualNorms,
                numericalRank, effectiveConditionNumber());
    }

    /** Moore-Penrose least-squares solution using the tolerance-truncated pseudoinverse. */
    public Vector solve(Vector rightHandSide) {
        return solveWithDiagnostics(rightHandSide).solution();
    }

    /**
     * Solves one right-hand side and reports its residual norm, numerical rank,
     * and retained-spectrum condition estimate.
     */
    public SvdLeastSquaresResult solveWithDiagnostics(Vector rightHandSide) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        if (rightHandSide.size() != u.rows())
            throw new IllegalArgumentException("right-hand side size must equal original matrix row count");
        double[] solution = new double[v.rows()];
        for (int component = 0; component < singularValues.length; component++) {
            double sigma = singularValues[component];
            if (sigma <= rankThreshold) continue;
            double projection = 0.0;
            for (int row = 0; row < u.rows(); row++)
                projection = Math.fma(u.get(row, component), rightHandSide.get(row), projection);
            double coefficient = projection / sigma;
            for (int row = 0; row < v.rows(); row++)
                solution[row] = Math.fma(v.get(row, component), coefficient, solution[row]);
        }
        Vector solutionVector = Vector.of(solution);
        Vector residual = originalMatrix.multiply(solutionVector).subtract(rightHandSide);
        return new SvdLeastSquaresResult(
                solutionVector, residual.norm2(), rank(), effectiveConditionNumber());
    }
}
