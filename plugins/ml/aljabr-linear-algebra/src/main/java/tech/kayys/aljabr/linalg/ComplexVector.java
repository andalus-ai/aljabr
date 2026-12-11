package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.StableNorm;

/**
 * Immutable complex vector stored as separate real and imaginary parts.
 *
 * <p>This is a deliberately small value type used to return complex
 * eigenvectors of real matrices. It is not a general complex linear-algebra
 * API: no complex matrix arithmetic is provided.</p>
 *
 * @param real the real parts
 * @param imaginary the imaginary parts; must have the same size as {@code real}
 */
public record ComplexVector(Vector real, Vector imaginary) {

    public ComplexVector {
        Objects.requireNonNull(real, "real");
        Objects.requireNonNull(imaginary, "imaginary");
        if (real.size() != imaginary.size())
            throw new IllegalArgumentException(
                    "real and imaginary parts must have equal size: " + real.size() + " and " + imaginary.size());
    }

    /** Returns the number of complex components. */
    public int size() { return real.size(); }

    /** Returns the Euclidean norm {@code sqrt(sum(|z_i|^2))}, computed without avoidable overflow. */
    public double norm2() {
        StableNorm norm = new StableNorm();
        for (int i = 0; i < size(); i++) {
            norm.add(real.get(i));
            norm.add(imaginary.get(i));
        }
        return norm.value();
    }

    /** Returns the component-wise complex conjugate. */
    public ComplexVector conjugate() {
        return new ComplexVector(real, imaginary.scale(-1.0));
    }

    /** Returns whether every imaginary part has magnitude at most {@code tolerance}. */
    public boolean isReal(double tolerance) {
        if (!Double.isFinite(tolerance) || tolerance < 0.0)
            throw new IllegalArgumentException("tolerance must be finite and non-negative");
        return imaginary.normInfinity() <= tolerance;
    }
}
