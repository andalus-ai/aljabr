package tech.kayys.aljabr.linalg;

import java.util.List;
import java.util.Objects;

/**
 * A scale-normalized shift polynomial derived from the trailing 2x2 block
 * of a real Hessenberg matrix.
 *
 * <p>If the trailing block is {@code [[a,b],[c,d]]}, this type stores a
 * positive scale {@code s = max(|a|,|b|,|c|,|d|)} and the coefficients
 * {@code trace = a/s + d/s} and
 * {@code determinant = (a/s)(d/s) - (b/s)(c/s)}. Thus the roots of
 * {@code x^2 - trace*x + determinant} are the trailing block eigenvalues
 * divided by {@code s}. Keeping the polynomial normalized makes its
 * coefficients bounded and suitable for a subsequent scaled Francis step.</p>
 *
 * <p>This is a shift descriptor only. It does not perform a QR step or
 * modify the Hessenberg matrix.</p>
 */
public final class RealSchurShift {
    private final double scale;
    private final double trace;
    private final double determinant;
    private final double discriminant;

    private RealSchurShift(double scale, double trace,
            double determinant, double discriminant) {
        this.scale = scale;
        this.trace = trace;
        this.determinant = determinant;
        this.discriminant = discriminant;
    }

    /**
     * Builds the normalized characteristic polynomial of the trailing
     * 2x2 block of a square matrix.
     *
     * @param hessenberg square matrix with at least two rows; callers normally
     *                   supply an upper Hessenberg matrix
     * @return a scale-normalized real single- or double-shift descriptor
     */
    public static RealSchurShift fromTrailingBlock(Matrix hessenberg) {
        Objects.requireNonNull(hessenberg, "hessenberg");
        if (hessenberg.rows() != hessenberg.columns()) {
            throw new IllegalArgumentException("trailing Schur shift requires a square matrix");
        }
        int n = hessenberg.rows();
        if (n < 2) {
            throw new IllegalArgumentException("trailing Schur shift requires at least a 2x2 matrix");
        }

        double a = hessenberg.get(n - 2, n - 2);
        double b = hessenberg.get(n - 2, n - 1);
        double c = hessenberg.get(n - 1, n - 2);
        double d = hessenberg.get(n - 1, n - 1);
        double scale = Math.max(Math.max(Math.abs(a), Math.abs(b)),
                Math.max(Math.abs(c), Math.abs(d)));
        if (scale == 0.0) {
            return new RealSchurShift(0.0, 0.0, 0.0, 0.0);
        }

        double as = a / scale;
        double bs = b / scale;
        double cs = c / scale;
        double ds = d / scale;
        double trace = as + ds;
        double determinant = Math.fma(as, ds, -bs * cs);
        double halfDifference = 0.5 * as - 0.5 * ds;
        // One quarter of the conventional quadratic discriminant:
        // ((a-d)/2)^2 + b*c. Every term is bounded in magnitude.
        double discriminant = Math.fma(halfDifference, halfDifference, bs * cs);
        return new RealSchurShift(scale, trace, determinant, discriminant);
    }

    /** Positive normalization scale; zero only for an all-zero trailing block. */
    public double scale() {
        return scale;
    }

    /** Normalized trace coefficient for {@code x^2 - trace*x + determinant}. */
    public double trace() {
        return trace;
    }

    /** Normalized determinant coefficient for {@code x^2 - trace*x + determinant}. */
    public double determinant() {
        return determinant;
    }

    /** One quarter of the normalized quadratic discriminant. */
    public double discriminant() {
        return discriminant;
    }

    /** True when the trailing block has a non-real conjugate eigenvalue pair. */
    public boolean hasComplexConjugatePair() {
        return discriminant < 0.0;
    }

    /**
     * Returns the trailing block eigenvalues in original matrix scale.
     * Complex pairs are ordered positive-imaginary first.
     */
    public List<Eigenvalue> eigenvalues() {
        if (scale == 0.0) {
            return List.of(Eigenvalue.real(0.0), Eigenvalue.real(0.0));
        }

        double halfTrace = 0.5 * trace;
        if (discriminant < 0.0) {
            double real = halfTrace * scale;
            double imaginary = Math.sqrt(-discriminant) * scale;
            requireFinite(real);
            requireFinite(imaginary);
            return List.of(new Eigenvalue(real, imaginary),
                    new Eigenvalue(real, -imaginary));
        }

        double root = Math.sqrt(discriminant);
        double q = halfTrace
                + Math.copySign(root, halfTrace == 0.0 ? 1.0 : halfTrace);
        double first;
        double second;
        if (q == 0.0) {
            first = halfTrace + root;
            second = halfTrace - root;
        } else {
            first = q;
            second = determinant / q;
        }

        double firstValue = first * scale;
        double secondValue = second * scale;
        requireFinite(firstValue);
        requireFinite(secondValue);
        return List.of(Eigenvalue.real(firstValue), Eigenvalue.real(secondValue));
    }

    private static void requireFinite(double value) {
        if (!Double.isFinite(value)) {
            throw new ArithmeticException(
                    "trailing Schur shift eigenvalue is not representable in double precision");
        }
    }
}
