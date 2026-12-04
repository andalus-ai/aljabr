package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * One implicit real single-shift QR step on an upper Hessenberg matrix.
 *
 * <p>The step uses a sequence of Givens rotations to introduce and chase the
 * single-subdiagonal bulge. The returned factors satisfy
 * {@code H_next = Q^T * H * Q}, where {@code Q} is orthogonal. This operation
 * is suitable when a real shift has been selected; a complex-conjugate shift
 * pair requires a Francis double-shift step and is deliberately not silently
 * approximated by this class.</p>
 */
public final class HessenbergQrStep {
    private final Matrix hessenberg;
    private final Matrix orthogonal;

    private HessenbergQrStep(Matrix hessenberg, Matrix orthogonal) {
        this.hessenberg = hessenberg;
        this.orthogonal = orthogonal;
    }

    /**
     * Applies one implicit single-real-shift QR step.
     *
     * @param input square upper Hessenberg matrix
     * @param shift finite real shift
     * @return transformed Hessenberg matrix and accumulated orthogonal factor
     */
    public static HessenbergQrStep singleShift(Matrix input, double shift) {
        Objects.requireNonNull(input, "input");
        if (input.rows() != input.columns()) {
            throw new IllegalArgumentException("Hessenberg QR step requires a square matrix");
        }
        if (!Double.isFinite(shift)) {
            throw new IllegalArgumentException("shift must be finite");
        }

        int n = input.rows();
        double[][] h = input.toArray();
        validateHessenberg(h);
        double[][] q = Matrix.identity(n).toArray();
        if (n == 1) {
            return new HessenbergQrStep(input, Matrix.identity(1));
        }

        for (int k = 0; k < n - 1; k++) {
            double x;
            double z;
            if (k == 0) {
                // The first column of (H - shift*I) supplies the initial
                // Givens vector; later vectors chase the generated bulge.
                double initialScale = Math.max(Math.abs(h[0][0]),
                        Math.max(Math.abs(shift), Math.abs(h[1][0])));
                if (initialScale == 0.0) {
                    x = 0.0;
                    z = 0.0;
                } else {
                    // Normalize before subtraction so opposite-sign large
                    // finite values cannot overflow while forming H[0,0]-shift.
                    x = h[0][0] / initialScale - shift / initialScale;
                    z = h[1][0] / initialScale;
                }
            } else {
                x = h[k][k - 1];
                z = h[k + 1][k - 1];
            }

            double rotationScale = Math.max(Math.abs(x), Math.abs(z));
            double cosine;
            double sine;
            if (rotationScale == 0.0) {
                cosine = 1.0;
                sine = 0.0;
            } else {
                double scaledX = x / rotationScale;
                double scaledZ = z / rotationScale;
                double scaledNorm = Math.hypot(scaledX, scaledZ);
                cosine = scaledX / scaledNorm;
                sine = scaledZ / scaledNorm;
            }

            // Left multiplication by G = [[c,s],[-s,c]].
            int firstColumn = Math.max(0, k - 1);
            for (int column = firstColumn; column < n; column++) {
                double upper = h[k][column];
                double lower = h[k + 1][column];
                h[k][column] = Math.fma(sine, lower, cosine * upper);
                h[k + 1][column] = Math.fma(-sine, upper, cosine * lower);
                requireFinite(h[k][column], "left Givens update");
                requireFinite(h[k + 1][column], "left Givens update");
            }

            // Right multiplication by G^T, completing the similarity step.
            for (int row = 0; row < n; row++) {
                double left = h[row][k];
                double right = h[row][k + 1];
                h[row][k] = Math.fma(sine, right, cosine * left);
                h[row][k + 1] = Math.fma(-sine, left, cosine * right);
                requireFinite(h[row][k], "right Givens update");
                requireFinite(h[row][k + 1], "right Givens update");

                double qLeft = q[row][k];
                double qRight = q[row][k + 1];
                q[row][k] = Math.fma(sine, qRight, cosine * qLeft);
                q[row][k + 1] = Math.fma(-sine, qLeft, cosine * qRight);
                requireFinite(q[row][k], "orthogonal factor update");
                requireFinite(q[row][k + 1], "orthogonal factor update");
            }

            // The bulge is eliminated at each chase position. Explicit zeros
            // keep the structural invariant exact for subsequent iterations.
            if (k > 0) {
                h[k + 1][k - 1] = 0.0;
            }
        }

        // Roundoff may leave signed zero; preserve exact Hessenberg structure.
        for (int row = 2; row < n; row++) {
            for (int column = 0; column < row - 1; column++) {
                h[row][column] = 0.0;
            }
        }
        return new HessenbergQrStep(Matrix.of(h), Matrix.of(q));
    }

    /** Returns the Hessenberg matrix after the QR similarity step. */
    public Matrix hessenberg() {
        return hessenberg;
    }

    /** Returns Q in {@code H_next = Q^T * H * Q}. */
    public Matrix orthogonal() {
        return orthogonal;
    }

    /** Reconstructs the input as {@code Q * H_next * Q^T}. */
    public Matrix reconstructOriginal() {
        return orthogonal.multiply(hessenberg).multiply(orthogonal.transpose());
    }

    /** Returns the Frobenius reconstruction residual for the supplied input. */
    public double residualNorm(Matrix original) {
        Objects.requireNonNull(original, "original");
        int n = hessenberg.rows();
        if (original.rows() != n || original.columns() != n) {
            throw new IllegalArgumentException("matrix shape must match the QR step");
        }
        Matrix reconstructed = reconstructOriginal();
        double norm = 0.0;
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                norm = Math.hypot(norm,
                        original.get(row, column) - reconstructed.get(row, column));
            }
        }
        return norm;
    }

    /** Returns max(abs(Q^T*Q - I)). */
    public double orthogonalityError() {
        int n = orthogonal.rows();
        double maximum = 0.0;
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                double dot = 0.0;
                for (int k = 0; k < n; k++) {
                    dot = Math.fma(orthogonal.get(k, row), orthogonal.get(k, column), dot);
                }
                maximum = Math.max(maximum,
                        Math.abs(dot - (row == column ? 1.0 : 0.0)));
            }
        }
        return maximum;
    }

    private static void validateHessenberg(double[][] matrix) {
        for (int row = 2; row < matrix.length; row++) {
            for (int column = 0; column < row - 1; column++) {
                if (matrix[row][column] != 0.0) {
                    throw new IllegalArgumentException("input must be upper Hessenberg");
                }
            }
        }
    }

    private static void requireFinite(double value, String operation) {
        if (!Double.isFinite(value)) {
            throw new ArithmeticException(operation
                    + " produced a non-finite value; the QR step is not representable");
        }
    }
}
