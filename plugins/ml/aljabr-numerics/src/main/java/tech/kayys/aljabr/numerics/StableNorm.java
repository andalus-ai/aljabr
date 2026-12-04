package tech.kayys.aljabr.numerics;

/**
 * Incremental, overflow- and underflow-resistant Euclidean norm accumulator.
 *
 * <p>The scaled sum-of-squares algorithm keeps the sum in a safe range while
 * values are added, avoiding the premature overflow and underflow of
 * {@code sqrt(sum(x*x))}. The final result can still be infinite when the
 * mathematical norm is outside the finite {@code double} range.</p>
 *
 * <p>Instances are mutable and intended for one calculation at a time.</p>
 */
public final class StableNorm {
    private double scale;
    private double scaledSumSquares = 1.0;

    /** Adds one finite value to this norm calculation. */
    public void add(double value) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException("norm values must be finite");
        }
        double magnitude = Math.abs(value);
        if (magnitude == 0.0) {
            return;
        }
        if (scale < magnitude) {
            double ratio = scale / magnitude;
            scaledSumSquares = 1.0 + scaledSumSquares * ratio * ratio;
            scale = magnitude;
        } else {
            double ratio = magnitude / scale;
            scaledSumSquares += ratio * ratio;
        }
    }

    /** Returns the Euclidean norm of all values added so far. */
    public double value() {
        return scale == 0.0 ? 0.0 : scale * Math.sqrt(scaledSumSquares);
    }
}
