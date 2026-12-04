package tech.kayys.aljabr.ml.statistics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class OnlineDescriptiveStatisticsTest {
    @Test
    void matchesBatchSummaryForIncrementalUpdates() {
        double[] values = {1.0, 2.0, 3.0, 4.0, 5.0};
        OnlineDescriptiveStatistics accumulator =
                new OnlineDescriptiveStatistics().addAll(values);

        DescriptiveStatistics.Summary expected = DescriptiveStatistics.summarize(values);
        DescriptiveStatistics.Summary actual = accumulator.summary();

        assertEquals(expected.count(), actual.count());
        assertEquals(expected.mean(), actual.mean(), 1e-14);
        assertEquals(expected.populationVariance(), actual.populationVariance(), 1e-14);
        assertEquals(expected.sampleVariance(), actual.sampleVariance(), 1e-14);
        assertEquals(expected.minimum(), actual.minimum());
        assertEquals(expected.maximum(), actual.maximum());
    }

    @Test
    void mergingPartitionsMatchesSinglePass() {
        OnlineDescriptiveStatistics left =
                new OnlineDescriptiveStatistics().addAll(new double[] {1.0, 2.0, 3.0});
        OnlineDescriptiveStatistics right =
                new OnlineDescriptiveStatistics().addAll(new double[] {4.0, 5.0, 6.0});
        OnlineDescriptiveStatistics merged = new OnlineDescriptiveStatistics()
                .merge(left).merge(right);
        DescriptiveStatistics.Summary expected =
                DescriptiveStatistics.summarize(new double[] {1, 2, 3, 4, 5, 6});

        assertEquals(expected.mean(), merged.summary().mean(), 1e-14);
        assertEquals(expected.sampleVariance(), merged.summary().sampleVariance(), 1e-14);
        assertEquals(6, merged.count());
        assertEquals(1.0, merged.summary().minimum());
        assertEquals(6.0, merged.summary().maximum());
    }

    @Test
    void rescalesWhenLaterObservationHasLargerMagnitude() {
        OnlineDescriptiveStatistics accumulator = new OnlineDescriptiveStatistics()
                .add(1e-200).add(2e-200).add(3e150);
        assertTrue(Double.isFinite(accumulator.summary().mean()));
        assertTrue(Double.isFinite(accumulator.summary().populationVariance()));
    }

    @Test
    void mergesZeroOnlyPartitions() {
        OnlineDescriptiveStatistics merged = new OnlineDescriptiveStatistics()
                .merge(new OnlineDescriptiveStatistics().add(0.0))
                .merge(new OnlineDescriptiveStatistics().add(0.0));
        assertEquals(2, merged.count());
        assertEquals(0.0, merged.summary().mean());
        assertEquals(0.0, merged.summary().populationVariance());
    }

    @Test
    void handlesAllZeroAndSingletonStreams() {
        OnlineDescriptiveStatistics zeros = new OnlineDescriptiveStatistics()
                .add(0.0).add(-0.0).add(0.0);
        assertEquals(0.0, zeros.summary().populationVariance());
        assertEquals(0.0, zeros.summary().sampleVariance());

        OnlineDescriptiveStatistics singleton = new OnlineDescriptiveStatistics().add(7.0);
        assertTrue(Double.isNaN(singleton.summary().sampleVariance()));
    }

    @Test
    void rejectsInvalidValuesAndEmptySummary() {
        OnlineDescriptiveStatistics accumulator = new OnlineDescriptiveStatistics();
        assertThrows(IllegalStateException.class, accumulator::summary);
        assertThrows(IllegalArgumentException.class, () -> accumulator.add(Double.POSITIVE_INFINITY));
    }

    @Test
    void sourceAccumulatorIsNotModifiedByMerge() {
        OnlineDescriptiveStatistics source =
                new OnlineDescriptiveStatistics().addAll(new double[] {2.0, 4.0});
        new OnlineDescriptiveStatistics().add(8.0).merge(source);
        assertEquals(3.0, source.summary().mean());
        assertEquals(2, source.count());
    }
}
