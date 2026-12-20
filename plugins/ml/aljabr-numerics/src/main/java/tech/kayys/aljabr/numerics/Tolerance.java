package tech.kayys.aljabr.numerics;

/**
 * Combined absolute and relative tolerance for floating-point comparisons.
 *
 * <p>Two finite values are close when their absolute difference is no greater
 * than max(absoluteTolerance, relativeTolerance * max(abs(a), abs(b))).</p>
 */
public record Tolerance(double absolute, double relative) {
    public Tolerance {
        if (!Double.isFinite(absolute) || absolute < 0.0) {
            throw new IllegalArgumentException("absolute tolerance must be finite and non-negative");
        }
        if (!Double.isFinite(relative) || relative < 0.0) {
            throw new IllegalArgumentException("relative tolerance must be finite and non-negative");
        }
    }

    /**
     * Creates a tolerance with no absolute floor. Useful for scale-invariant
     * rank and convergence decisions in numerical algorithms.
     */
    public static Tolerance relativeOnly(double relative) {
        return new Tolerance(0.0, relative);
    }

    public boolean isClose(double a, double b) {
        if (Double.isNaN(a) || Double.isNaN(b)) {
            return false;
        }
        if (a == b) {
            return true;
        }
        if (!Double.isFinite(a) || !Double.isFinite(b)) {
            return false;
        }

        double scale = Math.max(Math.abs(a), Math.abs(b));
        double difference = Math.abs(a - b);
        if (Double.isFinite(difference)) {
            return difference <= Math.max(absolute, relative * scale);
        }

        // The subtraction overflowed (opposite-sign values near Double.MAX_VALUE).
        // Normalize first so the relative comparison remains representable.
        // The absolute-tolerance branch cannot match: the true difference exceeds
        // Double.MAX_VALUE while absolute is finite.
        return Math.abs(a / scale - b / scale) <= relative;
    }
}
