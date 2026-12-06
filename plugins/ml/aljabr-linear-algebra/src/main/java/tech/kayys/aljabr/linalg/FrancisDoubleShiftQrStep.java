package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * One implicit real Francis double-shift QR step on an upper Hessenberg matrix.
 *
 * <p>The shift polynomial is obtained from the trailing 2x2 block. A
 * Householder bulge is introduced with
 * {@code (H^2 - trace(H22) H + det(H22) I)e1} and chased down the matrix.
 * All arithmetic is real; complex-conjugate shifts are represented by their
 * real quadratic polynomial. The returned factors satisfy
 * {@code H_next = Q^T * H * Q}.</p>
 *
 * <p>The input is normalized by its largest absolute entry before forming
 * the shift polynomial and reflectors. The result is rescaled after the
 * similarity transformation.</p>
 */
public final class FrancisDoubleShiftQrStep {
    private final Matrix hessenberg;
    private final Matrix orthogonal;

    private FrancisDoubleShiftQrStep(Matrix hessenberg, Matrix orthogonal) {
        this.hessenberg = hessenberg;
        this.orthogonal = orthogonal;
    }

    /**
     * Applies one implicit Francis double-shift step using the trailing 2x2
     * block's characteristic polynomial.
     *
     * @param input square upper Hessenberg matrix
     * @return transformed Hessenberg matrix and accumulated orthogonal factor
     */
    public static FrancisDoubleShiftQrStep apply(Matrix input) {
        return apply(input, null);
    }

    /**
     * Applies one Francis step using a repeated real exceptional shift.
     * The shift polynomial is {@code (x - exceptionalShift)^2}; this remains
     * a real double-shift polynomial and avoids introducing complex arithmetic.
     *
     * @param input square upper Hessenberg matrix
     * @param exceptionalShift finite real shift used as a repeated root
     * @return transformed Hessenberg matrix and accumulated orthogonal factor
     */
    public static FrancisDoubleShiftQrStep apply(Matrix input, double exceptionalShift) {
        if (!Double.isFinite(exceptionalShift)) {
            throw new IllegalArgumentException("exceptionalShift must be finite");
        }
        return apply(input, Double.valueOf(exceptionalShift));
    }

    private static FrancisDoubleShiftQrStep apply(Matrix input, Double exceptionalShift) {
        Objects.requireNonNull(input, "input");
        if (input.rows() != input.columns()) {
            throw new IllegalArgumentException("Francis QR step requires a square matrix");
        }

        int n = input.rows();
        double[][] h = input.toArray();
        validateHessenberg(h);
        double[][] q = Matrix.identity(n).toArray();
        if (n < 3) {
            return new FrancisDoubleShiftQrStep(input, Matrix.identity(n));
        }

        double scale = maxAbs(h);
        if (scale == 0.0) {
            return new FrancisDoubleShiftQrStep(input, Matrix.identity(n));
        }
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                h[row][column] /= scale;
            }
        }

        double a = h[n - 2][n - 2];
        double b = h[n - 2][n - 1];
        double c = h[n - 1][n - 2];
        double d = h[n - 1][n - 1];
        double trace;
        double determinant;
        if (exceptionalShift == null) {
            trace = a + d;
            determinant = Math.fma(a, d, -b * c);
        } else {
            double normalizedShift = exceptionalShift / scale;
            trace = 2.0 * normalizedShift;
            determinant = normalizedShift * normalizedShift;
            requireFinite(trace, "exceptional shift trace");
            requireFinite(determinant, "exceptional shift determinant");
        }

        // First column of the trailing-block shift polynomial, expanded
        // without constructing H^2 or subtracting potentially large shifts.
        double h00 = h[0][0];
        double x = Math.fma(h00, h00,
                Math.fma(h[0][1], h[1][0],
                        Math.fma(-trace, h00, determinant)));
        double y = h[1][0] * (h00 + h[1][1] - trace);
        double z = h[1][0] * h[2][1];

        for (int start = 0; start <= n - 2; start++) {
            int length = Math.min(3, n - start);
            double[] vector;
            if (start == 0) {
                vector = length == 3
                        ? new double[]{x, y, z}
                        : new double[]{x, y};
            } else {
                vector = new double[length];
                for (int i = 0; i < length; i++) {
                    vector[i] = h[start + i][start - 1];
                }
            }

            Reflector reflector = Reflector.from(vector);
            if (reflector == null) {
                continue;
            }

            // Left application: H <- P*H.
            int firstColumn = Math.max(0, start - 1);
            for (int column = firstColumn; column < n; column++) {
                double projection = 0.0;
                for (int i = 0; i < length; i++) {
                    projection = Math.fma(reflector.vector[i],
                            h[start + i][column], projection);
                }
                projection *= reflector.tau;
                requireFinite(projection, "left Householder projection");
                for (int i = 0; i < length; i++) {
                    h[start + i][column] = Math.fma(
                            -reflector.vector[i], projection, h[start + i][column]);
                    requireFinite(h[start + i][column], "left Householder update");
                }
            }

            // Right application: H <- H*P, completing the similarity.
            for (int row = 0; row < n; row++) {
                double projection = 0.0;
                for (int i = 0; i < length; i++) {
                    projection = Math.fma(h[row][start + i],
                            reflector.vector[i], projection);
                }
                projection *= reflector.tau;
                requireFinite(projection, "right Householder projection");
                for (int i = 0; i < length; i++) {
                    h[row][start + i] = Math.fma(
                            -projection, reflector.vector[i], h[row][start + i]);
                    requireFinite(h[row][start + i], "right Householder update");
                }
            }

            // Accumulate Q <- Q*P.
            for (int row = 0; row < n; row++) {
                double projection = 0.0;
                for (int i = 0; i < length; i++) {
                    projection = Math.fma(q[row][start + i],
                            reflector.vector[i], projection);
                }
                projection *= reflector.tau;
                for (int i = 0; i < length; i++) {
                    q[row][start + i] = Math.fma(
                            -projection, reflector.vector[i], q[row][start + i]);
                    requireFinite(q[row][start + i], "orthogonal factor update");
                }
            }

            // The first reflector introduces the bulge in column zero.
            // Subsequent reflectors chase it and restore the preceding
            // column to Hessenberg form.
            if (start > 0) {
                for (int row = start + 2; row < n; row++) {
                    h[row][start - 1] = 0.0;
                }
            }
        }

        double[][] result = new double[n][n];
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                result[row][column] = h[row][column] * scale;
                requireFinite(result[row][column], "Francis QR rescaling");
            }
        }
        for (int row = 2; row < n; row++) {
            for (int column = 0; column < row - 1; column++) {
                result[row][column] = 0.0;
            }
        }
        return new FrancisDoubleShiftQrStep(Matrix.of(result), Matrix.of(q));
    }

    /** Returns the Hessenberg matrix after the double-shift step. */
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

    /** Returns max(abs(Q^T*Q - I)). */
    public double orthogonalityError() {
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

    /** Returns the Frobenius reconstruction residual for the supplied input. */
    public double residualNorm(Matrix original) {
        Objects.requireNonNull(original, "original");
        int n = hessenberg.rows();
        if (original.rows() != n || original.columns() != n) {
            throw new IllegalArgumentException("matrix shape must match the Francis QR step");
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

    private static double maxAbs(double[][] matrix) {
        double maximum = 0.0;
        for (double[] row : matrix) {
            for (double value : row) {
                maximum = Math.max(maximum, Math.abs(value));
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
                    + " produced a non-finite value; the Francis step is not representable");
        }
    }

    /** Stable Householder reflector represented as I - tau*v*v^T, with v[0]=1. */
    private static final class Reflector {
        private final double[] vector;
        private final double tau;

        private Reflector(double[] vector, double tau) {
            this.vector = vector;
            this.tau = tau;
        }

        private static Reflector from(double[] source) {
            double norm = 0.0;
            for (double value : source) {
                norm = Math.hypot(norm, value);
            }
            if (norm == 0.0) {
                return null;
            }
            double x0 = source[0];
            double alpha = x0 >= 0.0 ? -norm : norm;
            double normalizedV0 = x0 / norm - alpha / norm;
            double[] vector = new double[source.length];
            vector[0] = 1.0;
            for (int i = 1; i < source.length; i++) {
                vector[i] = (source[i] / norm) / normalizedV0;
                requireFinite(vector[i], "Householder vector");
            }
            double tau = 1.0 - x0 / alpha;
            requireFinite(tau, "Householder coefficient");
            return new Reflector(vector, tau);
        }
    }
}
