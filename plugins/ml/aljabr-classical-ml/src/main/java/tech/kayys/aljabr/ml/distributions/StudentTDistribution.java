package tech.kayys.aljabr.ml.distributions;

import tech.kayys.aljabr.numerics.SpecialFunctions;

/**
 * Student's t-distribution with {@code degreesOfFreedom > 0}, reusing
 * {@link SpecialFunctions#logGamma(double)} and
 * {@link BetaDistribution#regularizedIncompleteBeta(double, double, double)}.
 */
public final class StudentTDistribution implements ContinuousDistribution {
    private final double df;
    private final double logNorm;

    public StudentTDistribution(double degreesOfFreedom) {
        if (!Double.isFinite(degreesOfFreedom) || degreesOfFreedom <= 0.0) {
            throw new IllegalArgumentException("degreesOfFreedom must be finite and positive");
        }
        this.df = degreesOfFreedom;
        this.logNorm = SpecialFunctions.logGamma((df + 1.0) * 0.5)
                - SpecialFunctions.logGamma(df * 0.5)
                - 0.5 * Math.log(df * Math.PI);
    }

    @Override
    public double pdf(double x) {
        return Math.exp(logPdf(x));
    }

    @Override
    public double logPdf(double x) {
        return logNorm - 0.5 * (df + 1.0) * Math.log1p((x * x) / df);
    }

    @Override
    public double cdf(double x) {
        if (x == 0.0) return 0.5;
        if (Double.isInfinite(x)) return x > 0.0 ? 1.0 : 0.0;
        double z = df / (df + x * x);
        double halfTail = 0.5 * BetaDistribution.regularizedIncompleteBeta(df * 0.5, 0.5, z);
        return x > 0.0 ? 1.0 - halfTail : halfTail;
    }

    @Override
    public double mean() {
        return df > 1.0 ? 0.0 : Double.NaN;
    }

    @Override
    public double variance() {
        if (df > 2.0) return df / (df - 2.0);
        if (df > 1.0) return Double.POSITIVE_INFINITY;
        return Double.NaN;
    }

    public double degreesOfFreedom() {
        return df;
    }
}
