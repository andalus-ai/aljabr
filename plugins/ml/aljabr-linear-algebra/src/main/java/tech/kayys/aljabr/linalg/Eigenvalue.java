package tech.kayys.aljabr.linalg;

/**
 * Immutable representation of a real or complex eigenvalue.
 *
 * <p>Complex values are represented by their real and imaginary components.
 * Real-valued decompositions can therefore expose eigenvalues without
 * discarding the conjugate-pair information produced by real Schur blocks.</p>
 *
 * @param real the real component
 * @param imaginary the imaginary component
 */
public record Eigenvalue(double real, double imaginary) {

    public Eigenvalue {
        if (!Double.isFinite(real) || !Double.isFinite(imaginary)) {
            throw new IllegalArgumentException("eigenvalue components must be finite");
        }
        // Canonicalize signed zero so equality and real-value checks are stable.
        if (real == 0.0) real = 0.0;
        if (imaginary == 0.0) imaginary = 0.0;
    }

    /** Creates a real eigenvalue. */
    public static Eigenvalue real(double value) {
        return new Eigenvalue(value, 0.0);
    }

    /** Returns whether this eigenvalue is real. */
    public boolean isReal() {
        return imaginary == 0.0;
    }

    /** Returns the complex magnitude, computed without avoidable overflow. */
    public double magnitude() {
        return Math.hypot(real, imaginary);
    }

    /** Returns the complex conjugate of this eigenvalue. */
    public Eigenvalue conjugate() {
        return new Eigenvalue(real, -imaginary);
    }
}
