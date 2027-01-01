package tech.kayys.aljabr.ml.distributions;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ProbabilityDistributionsTest {

    @Test
    void normalCdfAndPpfRoundTripAndKnownQuantiles() {
        NormalDistribution std = NormalDistribution.STANDARD;
        assertEquals(0.5, std.cdf(0.0), 1.0e-15);
        assertEquals(0.975, std.cdf(1.959963984540054), 1.0e-12);
        assertEquals(1.959963984540054, std.ppf(0.975), 1.0e-12);
        assertEquals(-1.959963984540054, std.ppf(0.025), 1.0e-12);
        assertEquals(0.3989422804014327, std.pdf(0.0), 1.0e-15);

        NormalDistribution n = new NormalDistribution(10.0, 2.5);
        for (double p : new double[]{1.0e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0 - 1.0e-6}) {
            assertEquals(p, n.cdf(n.ppf(p)), 1.0e-12);
        }
    }

    @Test
    void gammaAndChiSquaredMatchExponentialAndReferenceValues() {
        GammaDistribution exp = new GammaDistribution(1.0, 2.0);
        assertEquals(1.0 - Math.exp(-2.0 * 1.5), exp.cdf(1.5), 1.0e-13);
        assertEquals(0.5, exp.mean(), 1.0e-15);
        assertEquals(0.25, exp.variance(), 1.0e-15);

        ChiSquaredDistribution chi2 = new ChiSquaredDistribution(2.0);
        assertEquals(1.0 - Math.exp(-0.5 * 3.0), chi2.cdf(3.0), 1.0e-13);
        // chi2(1) at 1.96^2 = 3.841458820694124 -> CDF = 0.95
        ChiSquaredDistribution chi1 = new ChiSquaredDistribution(1.0);
        assertEquals(0.95, chi1.cdf(3.841458820694124), 1.0e-12);
    }

    @Test
    void betaMatchesUniformAndSymmetricIdentities() {
        BetaDistribution uniform = new BetaDistribution(1.0, 1.0);
        assertEquals(0.37, uniform.cdf(0.37), 1.0e-14);
        assertEquals(1.0, uniform.pdf(0.5), 1.0e-14);

        BetaDistribution b = new BetaDistribution(2.5, 5.0);
        BetaDistribution sym = new BetaDistribution(5.0, 2.5);
        assertEquals(1.0, b.cdf(0.3) + sym.cdf(0.7), 1.0e-13);
    }

    @Test
    void studentTMatchesCauchyAndConvergesToNormal() {
        // df = 1 is standard Cauchy: CDF(x) = 0.5 + atan(x) / pi
        StudentTDistribution cauchy = new StudentTDistribution(1.0);
        assertEquals(0.75, cauchy.cdf(1.0), 1.0e-13);
        assertEquals(0.25, cauchy.cdf(-1.0), 1.0e-13);
        assertTrue(Double.isNaN(cauchy.mean()));

        StudentTDistribution large = new StudentTDistribution(1000.0);
        assertEquals(NormalDistribution.STANDARD.cdf(1.96), large.cdf(1.96), 5.0e-4);
        assertEquals(1.0, large.cdf(2.0) + large.cdf(-2.0), 1.0e-14);
    }
}
