package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Orthogonal similarity reduction of a real square matrix to upper
 * Hessenberg form: {@code A = Q * H * Q^T}.
 *
 * <p>The reference implementation uses Householder reflectors and retains
 * the accumulated orthogonal factor. Entries below the first subdiagonal
 * are explicitly set to zero after each reflector.</p>
 */
public final class HessenbergDecomposition {
    private final Matrix hessenberg;
    private final Matrix orthogonal;

    private HessenbergDecomposition(Matrix hessenberg, Matrix orthogonal) {
        this.hessenberg = hessenberg;
        this.orthogonal = orthogonal;
    }

    /** Reduces a square matrix using Householder similarity transformations. */
    public static HessenbergDecomposition factor(Matrix matrix) {
        Objects.requireNonNull(matrix, "matrix");
        if (matrix.rows() != matrix.columns()) {
            throw new IllegalArgumentException("Hessenberg reduction requires a square matrix");
        }

        int n = matrix.rows();
        double[][] a = matrix.toArray();
        double[][] q = Matrix.identity(n).toArray();

        for (int k = 0; k < n - 2; k++) {
            int first = k + 1;
            int length = n - first;
            double norm = 0.0;
            for (int i = 0; i < length; i++) norm = Math.hypot(norm, a[first + i][k]);
            if (!Double.isFinite(norm)) {
                throw new ArithmeticException("Hessenberg Householder norm is not representable");
            }
            if (norm == 0.0) continue;

            // If the column already has zeros below the first subdiagonal,
            // no reflector is needed. Skipping it preserves an input that is
            // already in Hessenberg form and avoids gratuitous sign changes.
            boolean needsReduction = false;
            for (int i = 1; i < length; i++) {
                if (a[first + i][k] != 0.0) {
                    needsReduction = true;
                    break;
                }
            }
            if (!needsReduction) continue;

            double x0 = a[first][k];
            double alpha = x0 >= 0.0 ? -norm : norm;
            // Normalize before subtracting x0-alpha to avoid overflow.
            double normalizedV0 = x0 / norm - alpha / norm;
            double[] v = new double[length];
            v[0] = 1.0;
            for (int i = 1; i < length; i++) {
                v[i] = (a[first + i][k] / norm) / normalizedV0;
                requireFinite(v[i], "Householder vector");
            }
            double tau = 1.0 - x0 / alpha;

            // Left application: A <- H*A.
            for (int column = k; column < n; column++) {
                double dot = a[first][column];
                for (int i = 1; i < length; i++)
                    dot = Math.fma(v[i], a[first + i][column], dot);
                dot *= tau;
                requireFinite(dot, "left Householder projection");
                a[first][column] -= dot;
                requireFinite(a[first][column], "left Householder update");
                for (int i = 1; i < length; i++) {
                    a[first + i][column] = Math.fma(-v[i], dot, a[first + i][column]);
                    requireFinite(a[first + i][column], "left Householder update");
                }
            }

            // Right application: A <- A*H, completing the similarity transform.
            for (int row = 0; row < n; row++) {
                double dot = a[row][first];
                for (int i = 1; i < length; i++)
                    dot = Math.fma(a[row][first + i], v[i], dot);
                dot *= tau;
                requireFinite(dot, "right Householder projection");
                a[row][first] -= dot;
                requireFinite(a[row][first], "right Householder update");
                for (int i = 1; i < length; i++) {
                    a[row][first + i] = Math.fma(-dot, v[i], a[row][first + i]);
                    requireFinite(a[row][first + i], "right Householder update");
                }
            }

            // Accumulate Q <- Q*H.
            for (int row = 0; row < n; row++) {
                double dot = q[row][first];
                for (int i = 1; i < length; i++)
                    dot = Math.fma(q[row][first + i], v[i], dot);
                dot *= tau;
                requireFinite(dot, "orthogonal factor update");
                q[row][first] -= dot;
                for (int i = 1; i < length; i++) {
                    q[row][first + i] = Math.fma(-dot, v[i], q[row][first + i]);
                    requireFinite(q[row][first + i], "orthogonal factor update");
                }
            }

            a[first][k] = alpha;
            for (int row = first + 1; row < n; row++) a[row][k] = 0.0;
        }

        return new HessenbergDecomposition(Matrix.of(a), Matrix.of(q));
    }

    /** Returns H, with zeros below its first subdiagonal. */
    public Matrix hessenberg() {
        return hessenberg;
    }

    /** Returns the accumulated orthogonal matrix Q. */
    public Matrix orthogonal() {
        return orthogonal;
    }

    /** Reconstructs the original matrix as Q*H*Q-transpose. */
    public Matrix reconstruct() {
        return orthogonal.multiply(hessenberg).multiply(orthogonal.transpose());
    }

    /** Returns the Frobenius reconstruction residual for the supplied input. */
    public double residualNorm(Matrix original) {
        Objects.requireNonNull(original, "original");
        int n = hessenberg.rows();
        if (original.rows() != n || original.columns() != n) {
            throw new IllegalArgumentException("matrix shape must match the decomposition");
        }
        Matrix reconstructed = reconstruct();
        double norm = 0.0;
        for (int row = 0; row < n; row++)
            for (int column = 0; column < n; column++)
                norm = Math.hypot(norm, original.get(row, column) - reconstructed.get(row, column));
        return norm;
    }

    /** Returns max(abs(Q-transpose*Q - I)). */
    public double orthogonalityError() {
        int n = orthogonal.rows();
        double maximum = 0.0;
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                double dot = 0.0;
                for (int k = 0; k < n; k++)
                    dot = Math.fma(orthogonal.get(k, row), orthogonal.get(k, column), dot);
                maximum = Math.max(maximum, Math.abs(dot - (row == column ? 1.0 : 0.0)));
            }
        }
        return maximum;
    }

    private static void requireFinite(double value, String operation) {
        if (!Double.isFinite(value)) {
            throw new ArithmeticException(operation
                    + " produced a non-finite value; the reduction is not representable in double precision");
        }
    }
}
