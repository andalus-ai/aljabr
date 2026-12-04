package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Symmetric eigendecomposition using cyclic Jacobi rotations.
 * Eigenvalues are sorted in descending order and eigenvectors are columns.
 */
public final class SymmetricEigenDecomposition {
    private static final int MAX_SWEEPS = 100;

    private final double[] eigenvalues;
    private final Matrix eigenvectors;
    private final int sweepsPerformed;
    private final double finalOffDiagonalMagnitude;

    private SymmetricEigenDecomposition(
            double[] eigenvalues,
            Matrix eigenvectors,
            int sweepsPerformed,
            double finalOffDiagonalMagnitude) {
        this.eigenvalues = eigenvalues;
        this.eigenvectors = eigenvectors;
        this.sweepsPerformed = sweepsPerformed;
        this.finalOffDiagonalMagnitude = finalOffDiagonalMagnitude;
    }

    public static SymmetricEigenDecomposition factor(Matrix matrix) {
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance(), MAX_SWEEPS);
    }

    public static SymmetricEigenDecomposition factor(Matrix matrix, Tolerance tolerance) {
        return factor(matrix, tolerance, MAX_SWEEPS);
    }

    /**
     * Computes a symmetric eigendecomposition with an explicit upper bound on
     * cyclic Jacobi sweeps. The existing overloads retain their default limit.
     *
     * @param matrix the symmetric matrix to decompose
     * @param tolerance symmetry and convergence tolerance
     * @param maxSweeps maximum number of Jacobi sweeps; must be positive
     * @return the eigendecomposition
     * @throws IllegalArgumentException if the matrix is not square or maxSweeps is not positive
     * @throws ArithmeticException if the iteration limit is reached before convergence
     */
    public static SymmetricEigenDecomposition factor(
            Matrix matrix, Tolerance tolerance, int maxSweeps) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        if (maxSweeps < 1)
            throw new IllegalArgumentException("maxSweeps must be positive");
        if (matrix.rows() != matrix.columns())
            throw new IllegalArgumentException("symmetric eigendecomposition requires a square matrix");

        int n = matrix.rows();
        // Work on a dimensionless copy. Jacobi rotations are scale invariant,
        // while keeping entries near unity avoids loss of accuracy in the
        // rotation updates for matrices close to Double.MAX_VALUE.
        double matrixScale = 0.0;
        for (int row = 0; row < n; row++)
            for (int column = 0; column < n; column++)
                matrixScale = Math.max(matrixScale, Math.abs(matrix.get(row, column)));
        if (matrixScale == 0.0) matrixScale = 1.0;

        double[][] a = matrix.toArray();
        for (int row = 0; row < n; row++)
            for (int column = 0; column < n; column++)
                a[row][column] /= matrixScale;

        // Convert the absolute tolerance to the normalized workspace scale;
        // the relative component is evaluated from the normalized matrix.
        double threshold = tolerance.absolute() / matrixScale
                + Matrix.of(a).scaledNormInfinity(tolerance.relative());
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (Math.abs(a[i][j] - a[j][i]) > threshold)
                    throw new IllegalArgumentException("matrix must be symmetric within the configured tolerance");
                double average = 0.5 * a[i][j] + 0.5 * a[j][i];
                a[i][j] = average;
                a[j][i] = average;
            }
        }

        double[][] vectors = new double[n][n];
        for (int i = 0; i < n; i++) vectors[i][i] = 1.0;

        boolean converged = n < 2 || maximumAbsoluteOffDiagonal(a) <= threshold;
        int sweepsPerformed = 0;
        // Preserve the actual residual when the input is already converged;
        // in that case the sweep loop is intentionally skipped.
        double finalOffDiagonalMagnitude = maximumAbsoluteOffDiagonal(a);
        for (int sweep = 0; sweep < maxSweeps && !converged; sweep++) {
            for (int p = 0; p < n - 1; p++) {
                for (int q = p + 1; q < n; q++) {
                    double apq = a[p][q];
                    if (Math.abs(apq) <= threshold) continue;

                    // Halve before subtracting: (aqq - app) can overflow even when both
                    // diagonal entries and the resulting spectrum are finite.
                    double tau = (0.5 * a[q][q] - 0.5 * a[p][p]) / apq;
                    double t = Math.copySign(1.0, tau) /
                            (Math.abs(tau) + Math.hypot(1.0, tau));
                    double c = 1.0 / Math.hypot(1.0, t);
                    double s = t * c;
                    double app = a[p][p], aqq = a[q][q];
                    a[p][p] = app - t * apq;
                    a[q][q] = aqq + t * apq;
                    a[p][q] = 0.0;
                    a[q][p] = 0.0;

                    for (int k = 0; k < n; k++) {
                        if (k != p && k != q) {
                            double akp = a[k][p], akq = a[k][q];
                            double newP = c * akp - s * akq;
                            double newQ = s * akp + c * akq;
                            a[k][p] = newP; a[p][k] = newP;
                            a[k][q] = newQ; a[q][k] = newQ;
                        }
                        double vkp = vectors[k][p], vkq = vectors[k][q];
                        vectors[k][p] = c * vkp - s * vkq;
                        vectors[k][q] = s * vkp + c * vkq;
                    }
                }
            }
            sweepsPerformed++;
            finalOffDiagonalMagnitude = maximumAbsoluteOffDiagonal(a);
            if (finalOffDiagonalMagnitude <= threshold) converged = true;
        }
        if (!converged) throw new ArithmeticException(
                "Jacobi symmetric eigendecomposition did not converge within " + maxSweeps + " sweeps");

        // A final off-diagonal check avoids accepting a sweep that only became small after rotations.
        finalOffDiagonalMagnitude = maximumAbsoluteOffDiagonal(a);
        if (finalOffDiagonalMagnitude > threshold)
            throw new ArithmeticException("Jacobi symmetric eigendecomposition did not converge");

        int[] order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        for (int i = 0; i < n - 1; i++) {
            int best = i;
            for (int j = i + 1; j < n; j++)
                if (a[order[j]][order[j]] > a[order[best]][order[best]]) best = j;
            int swap = order[i]; order[i] = order[best]; order[best] = swap;
        }

        double[] values = new double[n];
        double[][] sortedVectors = new double[n][n];
        for (int j = 0; j < n; j++) {
            int source = order[j];
            values[j] = a[source][source] * matrixScale;
            for (int i = 0; i < n; i++) sortedVectors[i][j] = vectors[i][source];
        }
        return new SymmetricEigenDecomposition(
                values, Matrix.of(sortedVectors), sweepsPerformed,
                finalOffDiagonalMagnitude * matrixScale);
    }

    public double[] eigenvalues() { return eigenvalues.clone(); }

    /**
     * Returns the number of complete Jacobi sweeps performed.
     * An already diagonal matrix requires zero sweeps.
     */
    public int sweepsPerformed() { return sweepsPerformed; }

    /**
     * Returns the maximum absolute off-diagonal entry remaining after
     * convergence. This is an absolute measure in the input matrix's scale.
     */
    public double finalOffDiagonalMagnitude() { return finalOffDiagonalMagnitude; }

    /** Orthonormal eigenvectors stored as columns, ordered with eigenvalues(). */
    public Matrix eigenvectors() { return eigenvectors; }

    /**
     * Returns the Frobenius norm of the eigenpair residual matrix
     * {@code A * V - V * diag(lambda)} for the supplied original matrix.
     * The accumulation uses {@link Math#hypot} to reduce avoidable
     * overflow and underflow in the norm calculation.
     *
     * @param matrix the matrix that was decomposed
     * @return Frobenius norm of the eigenpair residual
     * @throws IllegalArgumentException if the matrix shape does not match
     */
    public double residualNorm(Matrix matrix) {
        Objects.requireNonNull(matrix, "matrix");
        int n = eigenvalues.length;
        if (matrix.rows() != n || matrix.columns() != n)
            throw new IllegalArgumentException("matrix shape must match the eigendecomposition");
        double norm = 0.0;
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                double value = 0.0;
                for (int k = 0; k < n; k++)
                    value = Math.fma(matrix.get(row, k), eigenvectors.get(k, column), value);
                value = Math.fma(-eigenvalues[column], eigenvectors.get(row, column), value);
                norm = Math.hypot(norm, value);
            }
        }
        return norm;
    }

    /**
     * Returns the maximum absolute entry of {@code V^T * V - I}.
     */
    public double orthogonalityError() {
        int n = eigenvalues.length;
        double maximum = 0.0;
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                double dot = 0.0;
                for (int k = 0; k < n; k++)
                    dot = Math.fma(eigenvectors.get(k, row), eigenvectors.get(k, column), dot);
                maximum = Math.max(maximum, Math.abs(dot - (row == column ? 1.0 : 0.0)));
            }
        }
        return maximum;
    }

    private static double maximumAbsoluteOffDiagonal(double[][] matrix) {
        double maximum = 0.0;
        for (int row = 0; row < matrix.length; row++)
            for (int column = row + 1; column < matrix.length; column++)
                maximum = Math.max(maximum, Math.abs(matrix[row][column]));
        return maximum;
    }

    /**
     * Reconstructs {@code V * diag(lambda) * V^T}.
     *
     * <p>Eigenvalues are normalized by their largest magnitude before the
     * dot products are accumulated. This avoids overflowing intermediate
     * products when the reconstructed matrix itself is finite but close to
     * the largest representable double.</p>
     */
    public Matrix reconstruct() {
        int n = eigenvalues.length;
        double scale = 0.0;
        for (double value : eigenvalues) scale = Math.max(scale, Math.abs(value));
        double[][] result = new double[n][n];
        if (scale == 0.0) return Matrix.of(result);

        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                double normalized = 0.0;
                for (int k = 0; k < n; k++) {
                    double normalizedEigenvalue = eigenvalues[k] / scale;
                    normalized = Math.fma(
                            eigenvectors.get(row, k) * normalizedEigenvalue,
                            eigenvectors.get(column, k),
                            normalized);
                }
                result[row][column] = normalized * scale;
            }
        }
        return Matrix.of(result);
    }
}
