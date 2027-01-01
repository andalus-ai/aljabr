package tech.kayys.aljabr.ml.distributions;

import tech.kayys.aljabr.numerics.SpecialFunctions;

/**
 * Beta distribution on {@code [0, 1]} with shape parameters {@code alpha > 0}
 * and {@code beta > 0}, reusing {@link SpecialFunctions#logBeta(double, double)}.
 */
public final class BetaDistribution implements ContinuousDistribution {
    private static final int MAX_ITERATIONS = 500;
    private static final double EPS = 1.0e-15;
    private static final double TINY = 1.0e-300;

    private final double alpha;
    private final double beta;
    private final double logBeta;

    public BetaDistribution(double alpha, double beta) {
        if (!Double.isFinite(alpha) || alpha <= 0.0) {
            throw new IllegalArgumentException("alpha must be finite and positive");
        }
        if (!Double.isFinite(beta) || beta <= 0.0) {
            throw new IllegalArgumentException("beta must be finite and positive");
        }
        this.alpha = alpha;
        this.beta = beta;
        this.logBeta = SpecialFunctions.logBeta(alpha, beta);
    }

    @Override
    public double pdf(double x) {
        if (x < 0.0 || x > 1.0) return 0.0;
        if (x == 0.0) {
            if (alpha < 1.0) return Double.POSITIVE_INFINITY;
            if (alpha == 1.0) return beta;
            return 0.0;
        }
        if (x == 1.0) {
            if (beta < 1.0) return Double.POSITIVE_INFINITY;
            if (beta == 1.0) return alpha;
            return 0.0;
        }
        return Math.exp(logPdf(x));
    }

    @Override
    public double logPdf(double x) {
        if (x < 0.0 || x > 1.0) return Double.NEGATIVE_INFINITY;
        if (x == 0.0 || x == 1.0) return Math.log(pdf(x));
        return (alpha - 1.0) * Math.log(x) + (beta - 1.0) * Math.log1p(-x) - logBeta;
    }

    @Override
    public double cdf(double x) {
        if (x <= 0.0) return 0.0;
        if (x >= 1.0) return 1.0;
        return regularizedIncompleteBeta(alpha, beta, x);
    }

    @Override
    public double mean() {
        return alpha / (alpha + beta);
    }

    @Override
    public double variance() {
        double sum = alpha + beta;
        return (alpha * beta) / (sum * sum * (sum + 1.0));
    }

    /** Regularized incomplete beta function {@code I_x(a, b)} using Lentz continued fraction. */
    public static double regularizedIncompleteBeta(double a, double b, double x) {
        if (x < 0.0 || x > 1.0 || Double.isNaN(x)) {
            throw new IllegalArgumentException("x must be in [0, 1]");
        }
        if (x == 0.0) return 0.0;
        if (x == 1.0) return 1.0;

        double bt = Math.exp(a * Math.log(x) + b * Math.log1p(-x) - SpecialFunctions.logBeta(a, b));
        if (x < (a + 1.0) / (a + b + 2.0)) {
            return bt * betaContinuedFraction(a, b, x) / a;
        } else {
            return 1.0 - bt * betaContinuedFraction(b, a, 1.0 - x) / b;
        }
    }

    private static double betaContinuedFraction(double a, double b, double x) {
        double qab = a + b;
        double qap = a + 1.0;
        double qam = a - 1.0;
        double c = 1.0;
        double d = 1.0 - qab * x / qap;
        if (Math.abs(d) < TINY) d = TINY;
        d = 1.0 / d;
        double h = d;
        for (int m = 1; m <= MAX_ITERATIONS; m++) {
            int m2 = 2 * m;
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if (Math.abs(d) < TINY) d = TINY;
            c = 1.0 + aa / c;
            if (Math.abs(c) < TINY) c = TINY;
            d = 1.0 / d;
            h *= d * c;

            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if (Math.abs(d) < TINY) d = TINY;
            c = 1.0 + aa / c;
            if (Math.abs(c) < TINY) c = TINY;
            d = 1.0 / d;
            double delta = d * c;
            h *= delta;
            if (Math.abs(delta - 1.0) <= EPS) {
                return h;
            }
        }
        throw new ArithmeticException("incomplete beta continued fraction did not converge");
    }
}
