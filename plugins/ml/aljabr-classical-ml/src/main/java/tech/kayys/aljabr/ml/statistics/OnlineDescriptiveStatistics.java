package tech.kayys.aljabr.ml.statistics;

import java.util.Objects;

/**
 * Mutable, single-writer accumulator for streaming univariate statistics.
 *
 * <p>The accumulator maintains a scale-normalized mean and centered sum of
 * squares. When a larger-magnitude observation arrives, its normalized state
 * is rescaled before the update. This avoids the common overflow failure of
 * a raw-sum or unscaled Welford accumulator. Independent accumulators can be
 * combined with {@link #merge(OnlineDescriptiveStatistics)}.</p>
 *
 * <p>Instances are not thread-safe. Use one accumulator per worker and merge
 * the completed worker states rather than sharing one instance concurrently.</p>
 */
public final class OnlineDescriptiveStatistics {
    private long count;
    private double scale;
    private double normalizedMean;
    private double normalizedM2;
    private double minimum = Double.POSITIVE_INFINITY;
    private double maximum = Double.NEGATIVE_INFINITY;

    /** Creates an empty accumulator. */
    public OnlineDescriptiveStatistics() {
    }

    /** Adds one finite observation and returns this accumulator. */
    public OnlineDescriptiveStatistics add(double observation) {
        if (!Double.isFinite(observation)) {
            throw new IllegalArgumentException("observation must be finite");
        }
        if (count == Long.MAX_VALUE) {
            throw new ArithmeticException("observation count exceeds Long.MAX_VALUE");
        }

        double magnitude = Math.abs(observation);
        if (magnitude > scale) {
            double ratio = scale == 0.0 ? 0.0 : scale / magnitude;
            normalizedMean *= ratio;
            normalizedM2 *= ratio * ratio;
            scale = magnitude;
        }

        double normalized = scale == 0.0 ? 0.0 : observation / scale;
        long nextCount = count + 1;
        double delta = normalized - normalizedMean;
        double nextMean = normalizedMean + delta / nextCount;
        normalizedM2 = Math.fma(delta, normalized - nextMean, normalizedM2);
        normalizedMean = nextMean;
        count = nextCount;
        minimum = Math.min(minimum, observation);
        maximum = Math.max(maximum, observation);
        return this;
    }

    /** Adds all observations in encounter order. */
    public OnlineDescriptiveStatistics addAll(double[] observations) {
        Objects.requireNonNull(observations, "observations");
        for (double observation : observations) add(observation);
        return this;
    }

    /**
     * Merges another accumulator into this one using the parallel centered
     * sum-of-squares identity. The source accumulator is not modified.
     */
    public OnlineDescriptiveStatistics merge(OnlineDescriptiveStatistics other) {
        Objects.requireNonNull(other, "other");
        if (other.count == 0) return this;
        if (count == 0) {
            count = other.count;
            scale = other.scale;
            normalizedMean = other.normalizedMean;
            normalizedM2 = other.normalizedM2;
            minimum = other.minimum;
            maximum = other.maximum;
            return this;
        }
        if (Long.MAX_VALUE - count < other.count) {
            throw new ArithmeticException("merged observation count exceeds Long.MAX_VALUE");
        }

        long mergedCount = count + other.count;
        double mergedScale = Math.max(scale, other.scale);
        if (mergedScale == 0.0) {
            count = mergedCount;
            normalizedMean = 0.0;
            normalizedM2 = 0.0;
            minimum = Math.min(minimum, other.minimum);
            maximum = Math.max(maximum, other.maximum);
            return this;
        }
        double leftRatio = scale / mergedScale;
        double rightRatio = other.scale / mergedScale;
        double leftMean = normalizedMean * leftRatio;
        double rightMean = other.normalizedMean * rightRatio;
        double leftM2 = normalizedM2 * leftRatio * leftRatio;
        double rightM2 = other.normalizedM2 * rightRatio * rightRatio;

        double delta = rightMean - leftMean;
        double rightWeight = (double) other.count / mergedCount;
        double crossWeight = ((double) count / mergedCount) * other.count;
        normalizedMean = Math.fma(delta, rightWeight, leftMean);
        normalizedM2 = leftM2 + rightM2 + delta * delta * crossWeight;
        scale = mergedScale;
        count = mergedCount;
        minimum = Math.min(minimum, other.minimum);
        maximum = Math.max(maximum, other.maximum);
        return this;
    }

    /** Number of observations accumulated. */
    public long count() {
        return count;
    }

    /** Whether no observations have been added. */
    public boolean isEmpty() {
        return count == 0;
    }

    /**
     * Returns an immutable summary. Sample variance is NaN for a singleton;
     * calling this method on an empty accumulator is an error.
     */
    public DescriptiveStatistics.Summary summary() {
        if (count == 0) {
            throw new IllegalStateException("cannot summarize an empty accumulator");
        }
        double mean = scale == 0.0 ? 0.0 : normalizedMean * scale;
        double populationVariance = count == 0 || normalizedM2 == 0.0
                ? 0.0
                : scaleProduct(normalizedM2 / count, scale);
        double sampleVariance = count > 1
                ? scaleProduct(normalizedM2 / (count - 1.0), scale)
                : Double.NaN;
        return new DescriptiveStatistics.Summary(count, mean, populationVariance,
                sampleVariance, minimum, maximum);
    }

    private static double scaleProduct(double normalizedVariance, double scale) {
        if (normalizedVariance == 0.0 || scale == 0.0) return 0.0;
        int varianceExponent = Math.getExponent(normalizedVariance);
        int scaleExponent = Math.getExponent(scale);
        double mantissa = Math.scalb(normalizedVariance, -varianceExponent)
                * Math.scalb(scale, -scaleExponent)
                * Math.scalb(scale, -scaleExponent);
        double result = Math.scalb(mantissa,
                varianceExponent + 2 * scaleExponent);
        if (!Double.isFinite(result)) {
            throw new ArithmeticException("variance exceeds the finite double range");
        }
        return result;
    }
}
