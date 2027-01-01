package tech.kayys.aljabr.ml.distributions;

/**
 * Chi-squared distribution with {@code degreesOfFreedom > 0}, backed by
 * {@link GammaDistribution}.
 */
public final class ChiSquaredDistribution implements ContinuousDistribution {
    private final double degreesOfFreedom;
    private final GammaDistribution gamma;

    public ChiSquaredDistribution(double degreesOfFreedom) {
        if (!Double.isFinite(degreesOfFreedom) || degreesOfFreedom <= 0.0) {
            throw new IllegalArgumentException("degreesOfFreedom must be finite and positive");
        }
        this.degreesOfFreedom = degreesOfFreedom;
        this.gamma = new GammaDistribution(degreesOfFreedom * 0.5, 0.5);
    }

    @Override
    public double pdf(double x) {
        return gamma.pdf(x);
    }

    @Override
    public double logPdf(double x) {
        return gamma.logPdf(x);
    }

    @Override
    public double cdf(double x) {
        return gamma.cdf(x);
    }

    @Override
    public double mean() {
        return degreesOfFreedom;
    }

    @Override
    public double variance() {
        return 2.0 * degreesOfFreedom;
    }

    public double degreesOfFreedom() {
        return degreesOfFreedom;
    }
}
