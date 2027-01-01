package tech.kayys.aljabr.ml.statistics;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class HypothesisTestsTest {

    @Test
    void oneSampleTTestMatchesReferenceValues() {
        double[] sample = {10.2, 9.8, 10.5, 10.1, 9.9, 10.3};
        var res = HypothesisTests.oneSampleTTest(sample, 10.0);
        // mean = 10.1333..., s = 0.2582..., se = 0.1054..., t = 1.264911..., df = 5
        assertEquals(5.0, res.degreesOfFreedom(), 1.0e-12);
        assertEquals(0.1333333333333333, res.meanDifference(), 1.0e-12);
        assertEquals(1.2649110640673518, res.statistic(), 1.0e-10);
        assertEquals(0.2616517662995284, res.pValue(), 1.0e-10);
    }

    @Test
    void oneSampleTTestHandlesZeroVariance() {
        double[] constant = {5.0, 5.0, 5.0};
        var exact = HypothesisTests.oneSampleTTest(constant, 5.0);
        assertEquals(0.0, exact.statistic());
        assertEquals(1.0, exact.pValue());

        var shifted = HypothesisTests.oneSampleTTest(constant, 4.0);
        assertEquals(Double.POSITIVE_INFINITY, shifted.statistic());
        assertEquals(0.0, shifted.pValue());
    }

    @Test
    void twoSampleWelchTTestMatchesReferenceValues() {
        double[] a = {12.0, 14.0, 15.0, 13.0, 16.0};
        double[] b = {8.0, 9.0, 10.0, 11.0, 7.0};
        var res = HypothesisTests.twoSampleWelchTTest(a, b);
        // meanA=14, meanB=9, varA=2.5, varB=2.5, se=sqrt(1)=1, t=5.0, df=8
        assertEquals(5.0, res.meanDifference(), 1.0e-12);
        assertEquals(5.0, res.statistic(), 1.0e-12);
        assertEquals(8.0, res.degreesOfFreedom(), 1.0e-12);
        assertEquals(0.001052825793366539, res.pValue(), 1.0e-8);
    }
}
