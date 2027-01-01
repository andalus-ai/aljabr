package tech.kayys.aljabr.ml.distributions;

import tech.kayys.aljabr.numerics.SpecialFunctions;

/**
 * Univariate Normal distribution {@code N(mu, sigma^2)}.
 *
 * <p>{@link #cdf(double)} uses {@link SpecialFunctions#erfc(double)} to avoid
 * tail cancellation. {@link #ppf(double)} uses Acklam's rational approximation
 * refined with two Halley steps for full double precision.</p>
 */
public final class NormalDistribution implements ContinuousDistribution {
    public static final NormalDistribution STANDARD = new NormalDistribution(0.0, 1.0);

    private static final double LOG_SQRT_2PI = 0.5 * Math.log(2.0 * Math.PI);
    private static final double SQRT_2 = Math.sqrt(2.0);

    private final double mean;
    private final double standardDeviation;

    public NormalDistribution(double mean, double standardDeviation) {
        if (!Double.isFinite(mean)) {
            throw new IllegalArgumentException("mean must be finite");
        }
        if (!Double.isFinite(standardDeviation) || standardDeviation <= 0.0) {
            throw new IllegalArgumentException("standardDeviation must be finite and positive");
        }
        this.mean = mean;
        this.standardDeviation = standardDeviation;
    }

    @Override
    public double pdf(double x) {
        return Math.exp(logPdf(x));
    }

    @Override
    public double logPdf(double x) {
        double z = (x - mean) / standardDeviation;
        return -LOG_SQRT_2PI - Math.log(standardDeviation) - 0.5 * z * z;
    }

    @Override
    public double cdf(double x) {
        double z = (x - mean) / standardDeviation;
        return 0.5 * SpecialFunctions.erfc(-z / SQRT_2);
    }

    /** Inverse CDF (quantile function) for probability {@code p in (0, 1)}. */
    public double ppf(double p) {
        if (Double.isNaN(p) || p < 0.0 || p > 1.0) {
            throw new IllegalArgumentException("probability must be in [0, 1]");
        }
        if (p == 0.0) return Double.NEGATIVE_INFINITY;
        if (p == 1.0) return Double.POSITIVE_INFINITY;
        double z = standardNormalInverseCdf(p);
        return Math.fma(standardDeviation, z, mean);
    }

    @Override
    public double mean() {
        return mean;
    }

    @Override
    public double variance() {
        return standardDeviation * standardDeviation;
    }

    public double standardDeviation() {
        return standardDeviation;
    }

    private static double standardNormalInverseCdf(double p) {
        // Acklam's rational approximation (relative error < 1.15e-9).
        final double pLow = 0.02425;
        final double pHigh = 1.0 - pLow;
        double x;
        if (p < pLow) {
            double q = Math.sqrt(-2.0 * Math.log(p));
            x = (((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q
                    - 2.400758277161838e+00) * q - 2.549732539343734e+00) * q
                    + 4.374664141464968e+00) * q + 2.938163982698783e+00)
                    / ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q
                    + 2.445134137142996e+00) * q + 3.754408661907416e+00) * q + 1.0);
        } else if (p <= pHigh) {
            double q = p - 0.5;
            double r = q * q;
            x = (((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r
                    - 2.759285104469687e+02) * r + 1.383577518672690e+02) * r
                    - 3.066479806614716e+01) * r + 2.506628277459239e+00) * q
                    / (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r
                    - 1.556989798598866e+02) * r + 6.680131188771972e+01) * r
                    - 1.328068155288572e+01) * r + 1.0);
        } else {
            double q = Math.sqrt(-2.0 * Math.log(1.0 - p));
            x = -(((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q
                    - 2.400758277161838e+00) * q - 2.549732539343734e+00) * q
                    + 4.374664141464968e+00) * q + 2.938163982698783e+00)
                    / ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q
                    + 2.445134137142996e+00) * q + 3.754408661907416e+00) * q + 1.0);
        }
        // Two Halley refinement steps achieve full double precision.
        for (int i = 0; i < 2; i++) {
            double err = 0.5 * SpecialFunctions.erfc(-x / SQRT_2) - p;
            double pdf = Math.exp(-LOG_SQRT_2PI - 0.5 * x * x);
            double u = err / pdf;
            x = x - u / (1.0 + 0.5 * x * u);
        }
        return x;
    }
}
