package tech.kayys.aljabr.ml.distributions;

import tech.kayys.aljabr.numerics.SpecialFunctions;

/**
 * Gamma distribution parameterized by {@code shape (alpha > 0)} and
 * {@code rate (beta > 0)}.
 *
 * <p>Uses {@link SpecialFunctions#logGamma(double)} and the regularized lower
 * incomplete gamma function {@code P(a, x)} computed by power series for
 * {@code x < a + 1} and Lentz continued fraction for {@code x >= a + 1}.</p>
 */
public final class GammaDistribution implements ContinuousDistribution {
    private static final int MAX_ITERATIONS = 500;
    private static final double EPS = 1.0e-15;
    private static final double TINY = 1.0e-300;

    private final double shape;
    private final double rate;
    private final double logNorm;

    public GammaDistribution(double shape, double rate) {
        if (!Double.isFinite(shape) || shape <= 0.0) {
            throw new IllegalArgumentException("shape must be finite and positive");
        }
        if (!Double.isFinite(rate) || rate <= 0.0) {
            throw new IllegalArgumentException("rate must be finite and positive");
        }
        this.shape = shape;
        this.rate = rate;
        this.logNorm = shape * Math.log(rate) - SpecialFunctions.logGamma(shape);
    }

    @Override
    public double pdf(double x) {
        if (x < 0.0) return 0.0;
        if (x == 0.0) {
            if (shape < 1.0) return Double.POSITIVE_INFINITY;
            if (shape == 1.0) return rate;
            return 0.0;
        }
        return Math.exp(logPdf(x));
    }

    @Override
    public double logPdf(double x) {
        if (x < 0.0) return Double.NEGATIVE_INFINITY;
        if (x == 0.0) {
            if (shape < 1.0) return Double.POSITIVE_INFINITY;
            if (shape == 1.0) return Math.log(rate);
            return Double.NEGATIVE_INFINITY;
        }
        return logNorm + (shape - 1.0) * Math.log(x) - rate * x;
    }

    @Override
    public double cdf(double x) {
        if (x <= 0.0) return 0.0;
        if (Double.isInfinite(x)) return 1.0;
        return regularizedGammaP(shape, rate * x);
    }

    @Override
    public double mean() {
        return shape / rate;
    }

    @Override
    public double variance() {
        return shape / (rate * rate);
    }

    public double shape() {
        return shape;
    }

    public double rate() {
        return rate;
    }

    /** Regularized lower incomplete gamma function {@code P(a, x) = gamma(a, x) / Gamma(a)}. */
    public static double regularizedGammaP(double a, double x) {
        if (a <= 0.0 || !Double.isFinite(a)) {
            throw new IllegalArgumentException("a must be finite and positive");
        }
        if (x < 0.0 || Double.isNaN(x)) {
            throw new IllegalArgumentException("x must be non-negative");
        }
        if (x == 0.0) return 0.0;
        if (Double.isInfinite(x)) return 1.0;

        double logGammaA = SpecialFunctions.logGamma(a);
        if (x < a + 1.0) {
            // Series representation.
            double ap = a;
            double term = 1.0 / a;
            double sum = term;
            for (int n = 1; n <= MAX_ITERATIONS; n++) {
                ap += 1.0;
                term *= x / ap;
                sum += term;
                if (Math.abs(term) <= Math.abs(sum) * EPS) {
                    return sum * Math.exp(-x + a * Math.log(x) - logGammaA);
                }
            }
            throw new ArithmeticException("incomplete gamma series did not converge for a=" + a + ", x=" + x);
        } else {
            // Modified Lentz continued fraction for Q(a, x) = 1 - P(a, x).
            double b = x + 1.0 - a;
            double c = 1.0 / TINY;
            double d = 1.0 / b;
            double h = d;
            for (int i = 1; i <= MAX_ITERATIONS; i++) {
                double an = -i * (i - a);
                b += 2.0;
                d = an * d + b;
                if (Math.abs(d) < TINY) d = TINY;
                c = b + an / c;
                if (Math.abs(c) < TINY) c = TINY;
                d = 1.0 / d;
                double delta = d * c;
                h *= delta;
                if (Math.abs(delta - 1.0) <= EPS) {
                    double q = Math.exp(-x + a * Math.log(x) - logGammaA) * h;
                    return Math.max(0.0, Math.min(1.0, 1.0 - q));
                }
            }
            throw new ArithmeticException("incomplete gamma continued fraction did not converge for a=" + a + ", x=" + x);
        }
    }
}
