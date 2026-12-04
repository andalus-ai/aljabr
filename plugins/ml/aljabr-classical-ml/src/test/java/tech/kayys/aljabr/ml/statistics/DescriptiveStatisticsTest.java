package tech.kayys.aljabr.ml.statistics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class DescriptiveStatisticsTest {
    @Test
    void computesMeanPopulationAndSampleVariance() {
        DescriptiveStatistics.Summary summary =
                DescriptiveStatistics.summarize(new double[] {1.0, 2.0, 3.0, 4.0});

        assertEquals(4, summary.count());
        assertEquals(2.5, summary.mean(), 1e-15);
        assertEquals(1.25, summary.populationVariance(), 1e-15);
        assertEquals(5.0 / 3.0, summary.sampleVariance(), 1e-15);
        assertEquals(1.0, summary.minimum());
        assertEquals(4.0, summary.maximum());
    }

    @Test
    void handlesLargeFiniteValuesWithoutMeanOverflow() {
        double maximum = Double.MAX_VALUE;
        DescriptiveStatistics.Summary summary =
                DescriptiveStatistics.summarize(new double[] {maximum, maximum});

        assertEquals(maximum, summary.mean());
        assertEquals(0.0, summary.populationVariance());
    }

    @Test
    void detectsUnrepresentableVariance() {
        assertThrows(ArithmeticException.class,
                () -> DescriptiveStatistics.summarize(
                        new double[] {-Double.MAX_VALUE, Double.MAX_VALUE}));
    }

    @Test
    void singletonHasUndefinedSampleVariance() {
        DescriptiveStatistics.Summary summary =
                DescriptiveStatistics.summarize(new double[] {7.0});
        assertTrue(Double.isNaN(summary.sampleVariance()));
        assertEquals(0.0, summary.populationVariance());
    }

    @Test
    void rejectsEmptyAndNonFiniteObservations() {
        assertThrows(IllegalArgumentException.class,
                () -> DescriptiveStatistics.summarize(new double[0]));
        assertThrows(IllegalArgumentException.class,
                () -> DescriptiveStatistics.summarize(new double[] {1.0, Double.NaN}));
    }
}
