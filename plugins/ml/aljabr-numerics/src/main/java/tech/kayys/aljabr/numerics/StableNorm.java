package tech.kayys.aljabr.numerics;

import java.util.Objects;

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

    /** Adds every finite element of {@code values} to this norm calculation. */
    public void addAll(double[] values) {
        Objects.requireNonNull(values, "values");
        for (double value : values) {
            add(value);
        }
    }

    /**
     * Combines another norm accumulator into this one without materializing an
     * intermediate norm, preserving overflow/underflow safety across partitions.
     */
    public void merge(StableNorm other) {
        Objects.requireNonNull(other, "other");
        if (other.scale == 0.0) {
            return;
        }
        if (scale == 0.0) {
            copyFrom(other);
        } else if (scale < other.scale) {
            double ratio = scale / other.scale;
            scaledSumSquares = other.scaledSumSquares + scaledSumSquares * ratio * ratio;
            scale = other.scale;
        } else {
            double ratio = other.scale / scale;
            scaledSumSquares += other.scaledSumSquares * ratio * ratio;
        }
    }

    /** Replaces this accumulator's state with a snapshot of {@code other}. */
    public void copyFrom(StableNorm other) {
        Objects.requireNonNull(other, "other");
        this.scale = other.scale;
        this.scaledSumSquares = other.scaledSumSquares;
    }

    /** Returns the Euclidean norm of all values added so far. */
    public double value() {
        return scale == 0.0 ? 0.0 : scale * Math.sqrt(scaledSumSquares);
    }
}
