package tech.kayys.aljabr.linalg;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Immutable real Schur representation {@code A = Q*T*Q^T}.
 *
 * <p>{@code T} is upper quasi-triangular: its diagonal is partitioned into
 * 1x1 real blocks and 2x2 blocks for complex-conjugate eigenvalue pairs.
 * This type validates and interprets a Schur form; it does not compute one.</p>
 */
public final class RealSchurForm {
    private final Matrix schur;
    private final Matrix orthogonal;

    private RealSchurForm(Matrix schur, Matrix orthogonal) {
        this.schur = schur;
        this.orthogonal = orthogonal;
    }

    /** Creates a Schur representation after validating its structural invariants. */
    public static RealSchurForm of(Matrix schur, Matrix orthogonal) {
        Objects.requireNonNull(schur, "schur");
        Objects.requireNonNull(orthogonal, "orthogonal");
        int n = schur.rows();
        if (n != schur.columns()) {
            throw new IllegalArgumentException("Schur matrix must be square");
        }
        if (orthogonal.rows() != n || orthogonal.columns() != n) {
            throw new IllegalArgumentException("orthogonal factor shape must match Schur matrix");
        }

        for (int row = 0; row < n; row++) {
            for (int column = 0; column < row - 1; column++) {
                if (schur.get(row, column) != 0.0) {
                    throw new IllegalArgumentException("Schur matrix must be upper quasi-triangular");
                }
            }
            if (row > 0 && schur.get(row, row - 1) != 0.0
                    && row > 1 && schur.get(row - 1, row - 2) != 0.0) {
                throw new IllegalArgumentException("Schur 2x2 blocks must not overlap");
            }
        }
        return new RealSchurForm(schur, orthogonal);
    }

    /** Returns the upper quasi-triangular Schur matrix T. */
    public Matrix schur() {
        return schur;
    }

    /** Returns the accumulated orthogonal matrix Q. */
    public Matrix orthogonal() {
        return orthogonal;
    }

    /**
     * Returns eigenvalues in Schur-block order. A complex 2x2 block contributes
     * its positive-imaginary value followed by its complex conjugate.
     */
    public List<Eigenvalue> eigenvalues() {
        List<Eigenvalue> result = new ArrayList<>(schur.rows());
        for (int i = 0; i < schur.rows();) {
            if (i + 1 < schur.rows() && schur.get(i + 1, i) != 0.0) {
                appendTwoByTwoEigenvalues(result, i);
                i += 2;
            } else {
                result.add(Eigenvalue.real(schur.get(i, i)));
                i++;
            }
        }
        return List.copyOf(result);
    }

    private void appendTwoByTwoEigenvalues(List<Eigenvalue> result, int i) {
        double a = schur.get(i, i);
        double b = schur.get(i, i + 1);
        double c = schur.get(i + 1, i);
        double d = schur.get(i + 1, i + 1);
        double scale = Math.max(Math.max(Math.abs(a), Math.abs(b)),
                Math.max(Math.abs(c), Math.abs(d)));
        if (scale == 0.0) {
            result.add(Eigenvalue.real(0.0));
            result.add(Eigenvalue.real(0.0));
            return;
        }

        // Work in a unit-sized scale so the discriminant and determinant
        // cannot overflow merely because the input block is large.
        double as = a / scale;
        double bs = b / scale;
        double cs = c / scale;
        double ds = d / scale;
        double halfDifference = 0.5 * as - 0.5 * ds;
        double halfTrace = 0.5 * as + 0.5 * ds;
        double discriminant = Math.fma(halfDifference, halfDifference, bs * cs);

        if (discriminant < 0.0) {
            double real = halfTrace * scale;
            double imaginary = Math.sqrt(-discriminant) * scale;
            requireFiniteEigenvalue(real, imaginary);
            result.add(new Eigenvalue(real, imaginary));
            result.add(new Eigenvalue(real, -imaginary));
            return;
        }

        double root = Math.sqrt(discriminant);
        // Use the cancellation-resistant quadratic formulation, then recover
        // the second root from the determinant.
        double q = halfTrace + Math.copySign(root, halfTrace == 0.0 ? 1.0 : halfTrace);
        double first;
        double second;
        if (q == 0.0) {
            first = halfTrace + root;
            second = halfTrace - root;
        } else {
            first = q;
            second = Math.fma(as, ds, -bs * cs) / q;
        }
        double firstValue = first * scale;
        double secondValue = second * scale;
        requireFiniteEigenvalue(firstValue, 0.0);
        requireFiniteEigenvalue(secondValue, 0.0);
        result.add(Eigenvalue.real(firstValue));
        result.add(Eigenvalue.real(secondValue));
    }

    /** Reconstructs the represented matrix as Q*T*Q-transpose. */
    public Matrix reconstruct() {
        return orthogonal.multiply(schur).multiply(orthogonal.transpose());
    }

    /** Returns the Frobenius reconstruction residual for the supplied matrix. */
    public double residualNorm(Matrix original) {
        Objects.requireNonNull(original, "original");
        int n = schur.rows();
        if (original.rows() != n || original.columns() != n) {
            throw new IllegalArgumentException("matrix shape must match the Schur form");
        }
        Matrix reconstructed = reconstruct();
        double norm = 0.0;
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                norm = Math.hypot(norm,
                        original.get(row, column) - reconstructed.get(row, column));
            }
        }
        return norm;
    }

    /**
     * Returns the Frobenius reconstruction residual relative to the
     * Frobenius norm of the supplied original matrix.
     *
     * <p>This scale-independent diagnostic is useful when comparing
     * decompositions of matrices with very different magnitudes. For a zero
     * original matrix, the result is zero when reconstruction is exact and
     * positive infinity otherwise.</p>
     */
    public double relativeResidualNorm(Matrix original) {
        Objects.requireNonNull(original, "original");
        int n = schur.rows();
        if (original.rows() != n || original.columns() != n) {
            throw new IllegalArgumentException("matrix shape must match the Schur form");
        }

        double originalNorm = 0.0;
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                originalNorm = Math.hypot(originalNorm, original.get(row, column));
            }
        }
        double residual = residualNorm(original);
        if (originalNorm == 0.0) {
            return residual == 0.0 ? 0.0 : Double.POSITIVE_INFINITY;
        }
        return residual / originalNorm;
    }

    /** Returns max(abs(Q-transpose*Q - I)). */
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

    private static void requireFiniteEigenvalue(double real, double imaginary) {
        if (!Double.isFinite(real) || !Double.isFinite(imaginary)) {
            throw new ArithmeticException("Schur block eigenvalue is not representable in double precision");
        }
    }
}
