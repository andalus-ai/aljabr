package tech.kayys.aljabr.ml.statistics;

import java.util.Objects;

/**
 * Stable descriptive statistics for finite double-precision observations.
 *
 * <p>Accumulation is performed after scaling by the largest absolute
 * observation. This avoids avoidable overflow in means and centered sums
 * of squares. A variance that is outside the finite {@code double} range
 * is reported as an {@link ArithmeticException}, rather than infinity.</p>
 */
public final class DescriptiveStatistics {
    private DescriptiveStatistics() {
    }

    /** Immutable summary using population and unbiased sample variance. */
    public record Summary(
            long count,
            double mean,
            double populationVariance,
            double sampleVariance,
            double minimum,
            double maximum) {
        public Summary {
            if (count < 1) throw new IllegalArgumentException("count must be positive");
        }

        public double populationStandardDeviation() {
            return Math.sqrt(populationVariance);
        }

        public double sampleStandardDeviation() {
            return Math.sqrt(sampleVariance);
        }
    }

    /** Summarizes a non-empty array of finite observations. */
    public static Summary summarize(double[] observations) {
        Objects.requireNonNull(observations, "observations");
        if (observations.length == 0) {
            throw new IllegalArgumentException("observations must not be empty");
        }

        double scale = 0.0;
        double minimum = Double.POSITIVE_INFINITY;
        double maximum = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < observations.length; i++) {
            double value = observations[i];
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException("observations[" + i + "] must be finite");
            }
            scale = Math.max(scale, Math.abs(value));
            minimum = Math.min(minimum, value);
            maximum = Math.max(maximum, value);
        }

        if (scale == 0.0) {
            return new Summary(observations.length, 0.0, 0.0,
                    observations.length > 1 ? 0.0 : Double.NaN, minimum, maximum);
        }

        // Compensated sum of normalized values; the normalized mean remains
        // bounded by one even when the original values approach MAX_VALUE.
        double normalizedSum = 0.0;
        double sumCompensation = 0.0;
        for (double value : observations) {
            double adjusted = value / scale - sumCompensation;
            double next = normalizedSum + adjusted;
            sumCompensation = (next - normalizedSum) - adjusted;
            normalizedSum = next;
        }
        double normalizedMean = normalizedSum / observations.length;
        double mean = normalizedMean * scale;

        // A second compensated pass avoids the cancellation inherent in
        // E[x^2] - E[x]^2 and keeps every squared deviation bounded.
        double sumSquares = 0.0;
        double squareCompensation = 0.0;
        for (double value : observations) {
            double deviation = value / scale - normalizedMean;
            double term = deviation * deviation;
            double adjusted = term - squareCompensation;
            double next = sumSquares + adjusted;
            squareCompensation = (next - sumSquares) - adjusted;
            sumSquares = next;
        }

        double populationNormalized = sumSquares / observations.length;
        double populationVariance = scaleProduct(populationNormalized, scale, scale);
        double sampleVariance = observations.length > 1
                ? scaleProduct(sumSquares / (observations.length - 1.0), scale, scale)
                : Double.NaN;
        return new Summary(observations.length, mean, populationVariance,
                sampleVariance, minimum, maximum);
    }

    private static double scaleProduct(double factor, double first, double second) {
        if (factor == 0.0 || first == 0.0 || second == 0.0) return 0.0;
        // Decompose operands before multiplication so a harmless intermediate
        // overflow does not hide a representable final result.
        int firstExponent = Math.getExponent(first);
        int secondExponent = Math.getExponent(second);
        int factorExponent = Math.getExponent(factor);
        double mantissa = Math.scalb(first, -firstExponent)
                * Math.scalb(second, -secondExponent)
                * Math.scalb(factor, -factorExponent);
        double result = Math.scalb(mantissa,
                firstExponent + secondExponent + factorExponent);
        if (!Double.isFinite(result)) {
            throw new ArithmeticException("variance exceeds the finite double range");
        }
        return result;
    }
}
