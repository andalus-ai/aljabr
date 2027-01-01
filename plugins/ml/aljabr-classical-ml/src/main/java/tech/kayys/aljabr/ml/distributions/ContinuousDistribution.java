package tech.kayys.aljabr.ml.distributions;

/**
 * Common contract for univariate continuous probability distributions.
 */
public interface ContinuousDistribution {
    double pdf(double x);

    double logPdf(double x);

    double cdf(double x);

    double mean();

    double variance();
}
