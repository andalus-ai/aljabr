package tech.kayys.aljabr.ml.statistics;

import java.util.Objects;

import tech.kayys.aljabr.ml.distributions.StudentTDistribution;
import tech.kayys.aljabr.numerics.CompensatedSum;

/**
 * Parametric hypothesis tests built on {@link StudentTDistribution} and
 * {@link CompensatedSum}.
 */
public final class HypothesisTests {
    private HypothesisTests() {}

    /** Result of a two-sided Student's t-test. */
    public record TTestResult(
            double statistic,
            double degreesOfFreedom,
            double pValue,
            double meanDifference) {}

    /**
     * Two-sided one-sample t-test for {@code H0: mean(sample) == hypothesizedMean}.
     */
    public static TTestResult oneSampleTTest(double[] sample, double hypothesizedMean) {
        Objects.requireNonNull(sample, "sample");
        if (sample.length < 2) {
            throw new IllegalArgumentException("sample must contain at least 2 observations");
        }
        if (!Double.isFinite(hypothesizedMean)) {
            throw new IllegalArgumentException("hypothesizedMean must be finite");
        }
        double mean = mean(sample);
        double variance = sampleVariance(sample, mean);
        double df = sample.length - 1.0;
        double diff = mean - hypothesizedMean;
        if (variance == 0.0) {
            if (diff == 0.0) {
                return new TTestResult(0.0, df, 1.0, 0.0);
            }
            return new TTestResult(Math.copySign(Double.POSITIVE_INFINITY, diff), df, 0.0, diff);
        }
        double standardError = Math.sqrt(variance / sample.length);
        double t = diff / standardError;
        double pValue = twoSidedPValue(t, df);
        return new TTestResult(t, df, pValue, diff);
    }

    /**
     * Two-sided Welch's two-sample t-test (unequal variances) for
     * {@code H0: mean(a) == mean(b)}.
     */
    public static TTestResult twoSampleWelchTTest(double[] a, double[] b) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(b, "b");
        if (a.length < 2 || b.length < 2) {
            throw new IllegalArgumentException("each sample must contain at least 2 observations");
        }
        double meanA = mean(a);
        double meanB = mean(b);
        double varA = sampleVariance(a, meanA);
        double varB = sampleVariance(b, meanB);
        double seA = varA / a.length;
        double seB = varB / b.length;
        double seSum = seA + seB;
        double diff = meanA - meanB;
        if (seSum == 0.0) {
            double fallbackDf = a.length + b.length - 2.0;
            if (diff == 0.0) {
                return new TTestResult(0.0, fallbackDf, 1.0, 0.0);
            }
            return new TTestResult(Math.copySign(Double.POSITIVE_INFINITY, diff), fallbackDf, 0.0, diff);
        }
        double t = diff / Math.sqrt(seSum);
        double denom = (seA * seA) / (a.length - 1.0) + (seB * seB) / (b.length - 1.0);
        double df = (seSum * seSum) / denom;
        double pValue = twoSidedPValue(t, df);
        return new TTestResult(t, df, pValue, diff);
    }

    private static double twoSidedPValue(double t, double df) {
        double absT = Math.abs(t);
        StudentTDistribution dist = new StudentTDistribution(df);
        double upperTail = 1.0 - dist.cdf(absT);
        return Math.max(0.0, Math.min(1.0, 2.0 * upperTail));
    }

    private static double mean(double[] values) {
        CompensatedSum sum = new CompensatedSum();
        for (int i = 0; i < values.length; i++) {
            double v = values[i];
            if (!Double.isFinite(v)) {
                throw new IllegalArgumentException("sample value must be finite at index " + i);
            }
            sum.add(v);
        }
        return sum.value() / values.length;
    }

    private static double sampleVariance(double[] values, double mean) {
        CompensatedSum sq = new CompensatedSum();
        for (double v : values) {
            double d = v - mean;
            sq.add(d * d);
        }
        return sq.value() / (values.length - 1.0);
    }
}
