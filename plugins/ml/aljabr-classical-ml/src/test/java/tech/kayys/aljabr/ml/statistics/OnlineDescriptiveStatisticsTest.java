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

    @Test
    void partitionMergeOrderMatchesBatchForLargeOffsetValues() {
        double[] values = {
                1.0e150,
                1.0e150 + 1.0e135,
                1.0e150 + 2.0e135,
                1.0e150 + 3.0e135,
                1.0e150 + 4.0e135,
                1.0e150 + 5.0e135
        };
        DescriptiveStatistics.Summary expected = DescriptiveStatistics.summarize(values);

        OnlineDescriptiveStatistics first = new OnlineDescriptiveStatistics()
                .addAll(new double[] {values[0]});
        OnlineDescriptiveStatistics middle = new OnlineDescriptiveStatistics()
                .addAll(new double[] {values[1], values[2], values[3]});
        OnlineDescriptiveStatistics last = new OnlineDescriptiveStatistics()
                .addAll(new double[] {values[4], values[5]});

        OnlineDescriptiveStatistics forward = new OnlineDescriptiveStatistics()
                .merge(first).merge(middle).merge(last);
        OnlineDescriptiveStatistics reverse = new OnlineDescriptiveStatistics()
                .merge(last).merge(middle).merge(first);

        assertSummaryClose(expected, forward.summary());
        assertSummaryClose(expected, reverse.summary());
        assertSummaryClose(forward.summary(), reverse.summary());
    }

    private static void assertSummaryClose(
            DescriptiveStatistics.Summary expected,
            DescriptiveStatistics.Summary actual) {
        assertEquals(expected.count(), actual.count());
        assertEquals(expected.mean(), actual.mean(), Math.abs(expected.mean()) * 1.0e-14);
        assertEquals(expected.populationVariance(), actual.populationVariance(),
                Math.abs(expected.populationVariance()) * 1.0e-12);
        assertEquals(expected.sampleVariance(), actual.sampleVariance(),
                Math.abs(expected.sampleVariance()) * 1.0e-12);
        assertEquals(expected.minimum(), actual.minimum());
        assertEquals(expected.maximum(), actual.maximum());
    }

    @Test
    void selfMergeDuplicatesTheObservationSetWithoutAliasing() {
        OnlineDescriptiveStatistics accumulator = new OnlineDescriptiveStatistics()
                .addAll(new double[] {1.0, 2.0, 4.0});
        DescriptiveStatistics.Summary before = accumulator.summary();

        accumulator.merge(accumulator);

        assertEquals(6, accumulator.count());
        assertEquals(before.mean(), accumulator.summary().mean(), 0.0);
        assertEquals(before.populationVariance(), accumulator.summary().populationVariance(), 1.0e-14);
        assertEquals(before.minimum(), accumulator.summary().minimum());
        assertEquals(before.maximum(), accumulator.summary().maximum());
    }
}
