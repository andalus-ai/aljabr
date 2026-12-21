package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import java.util.BitSet;
import org.junit.jupiter.api.Test;

class SeriesStatisticsTest {
    @Test void computesExactIntegerSummaryAndPopulationAndSampleVariance() {
        Series series = Series.of("measure", 1L, 2L, 3L);
        SeriesStatistics stats = series.statistics();

        assertEquals(3L, stats.count());
        assertEquals(0L, stats.nullCount());
        assertEquals(6L, stats.sum().orElseThrow().longValue());
        assertEquals(2.0, stats.mean().orElseThrow(), 0.0);
        assertEquals(1L, stats.min().orElseThrow());
        assertEquals(3L, stats.max().orElseThrow());
        assertEquals(2.0 / 3.0, stats.populationVariance().orElseThrow(), 1e-15);
        assertEquals(1.0, stats.sampleVariance().orElseThrow(), 1e-15);
        assertEquals(Math.sqrt(2.0 / 3.0), stats.populationStandardDeviation().orElseThrow(), 1e-15);
        assertEquals(1.0, stats.sampleStandardDeviation().orElseThrow(), 1e-15);
        assertEquals(Math.sqrt(2.0 / 3.0), series.populationStandardDeviation().orElseThrow(), 1e-15);
        assertEquals(1.0, series.sampleStandardDeviation().orElseThrow(), 1e-15);
    }

    @Test void excludesNullsAndPreservesFloatingSumStability() {
        BitSet nulls = new BitSet(); nulls.set(1);
        Series series = new Series("value", DoubleColumn.nullable(
                new double[]{1.0e16, 0.0, 1.0, -1.0e16}, nulls));
        SeriesStatistics stats = series.statistics();

        assertEquals(3L, stats.count());
        assertEquals(1L, stats.nullCount());
        assertEquals(1.0, stats.sum().orElseThrow().doubleValue(), 0.0);
        assertEquals(1.0 / 3.0, stats.mean().orElseThrow(), 1e-15);
    }

    @Test void emptyAndAllNullSeriesHaveAbsentNumericResults() {
        Series empty = Series.of("empty", new long[0]);
        Series allNull = new Series("missing", LongColumn.nullable(new long[]{0, 0}, bitSet(0, 1)));

        assertEquals(0L, empty.count());
        assertTrue(empty.statistics().sum().isEmpty());
        assertTrue(empty.statistics().mean().isEmpty());
        assertTrue(empty.statistics().sampleVariance().isEmpty());
        assertTrue(empty.populationStandardDeviation().isEmpty());
        assertTrue(empty.sampleStandardDeviation().isEmpty());
        assertEquals(2L, allNull.nullCount());
        assertTrue(allNull.statistics().min().isEmpty());
    }

    @Test void floatingVarianceRemainsStableForLargeOffsetSmallSpreadValues() {
        Series series = Series.of("value", 1.0e16, 1.0e16 + 2.0, 1.0e16 + 4.0);
        SeriesStatistics stats = series.statistics();

        assertEquals(1.0e16 + 2.0, stats.mean().orElseThrow(), 0.0);
        assertEquals(8.0 / 3.0, stats.populationVariance().orElseThrow(), 1e-15);
        assertEquals(4.0, stats.sampleVariance().orElseThrow(), 0.0);
    }

    @Test void integerVarianceRemainsStableForLargeOffsetSmallSpreadValues() {
        Series series = Series.of("value", 10_000_000_000_000_000L,
                10_000_000_000_000_002L, 10_000_000_000_000_004L);
        SeriesStatistics stats = series.statistics();

        assertEquals(10_000_000_000_000_002.0, stats.mean().orElseThrow(), 0.0);
        assertEquals(8.0 / 3.0, stats.populationVariance().orElseThrow(), 1e-15);
        assertEquals(4.0, stats.sampleVariance().orElseThrow(), 0.0);
    }

    @Test void integerVarianceRetainsSmallSpreadNearInt64PrecisionLimit() {
        Series series = Series.of("value",
                3_000_000_000_000_000_000L,
                3_000_000_000_000_000_002L,
                3_000_000_000_000_000_004L);

        SeriesStatistics stats = series.statistics();

        assertEquals(8.0 / 3.0, stats.populationVariance().orElseThrow(), 1e-15);
        assertEquals(4.0, stats.sampleVariance().orElseThrow(), 1e-15);
        assertEquals(Math.sqrt(8.0 / 3.0), stats.populationStandardDeviation().orElseThrow(), 1e-15);
    }

    @Test void decimalStatisticsKeepExactSumAndBounds() {
        Series values = Series.of("decimal", new java.math.BigDecimal("0.1"),
                new java.math.BigDecimal("0.2"), new java.math.BigDecimal("0.3"));
        SeriesStatistics stats = values.statistics();
        assertEquals(new java.math.BigDecimal("0.6"), stats.sum().orElseThrow());
        assertEquals(new java.math.BigDecimal("0.1"), stats.min().orElseThrow());
        assertEquals(new java.math.BigDecimal("0.3"), stats.max().orElseThrow());
        assertEquals(0.2, stats.mean().orElseThrow(), 1e-15);
        assertEquals(3L, stats.count());
    }

    @Test void decimalVarianceRetainsSmallSpreadAtLargeOffsets() {
        Series series = Series.of("value",
                new java.math.BigDecimal("100000000000000000000"),
                new java.math.BigDecimal("100000000000000000002"),
                new java.math.BigDecimal("100000000000000000004"));

        SeriesStatistics stats = series.statistics();

        assertEquals(1.0e20, stats.mean().orElseThrow(), 0.0);
        assertEquals(8.0 / 3.0, stats.populationVariance().orElseThrow(), 1e-15);
        assertEquals(4.0, stats.sampleVariance().orElseThrow(), 0.0);
    }

    @Test void singleValueHasZeroPopulationVarianceAndNoSampleVariance() {
        SeriesStatistics stats = Series.of("one", 42.0).statistics();
        assertEquals(0.0, stats.populationVariance().orElseThrow(), 0.0);
        assertTrue(stats.sampleVariance().isEmpty());
        assertEquals(0.0, stats.populationStandardDeviation().orElseThrow(), 0.0);
        assertTrue(stats.sampleStandardDeviation().isEmpty());
    }

    @Test void rejectsNonNumericSeriesAndDetectsIntegerSumOverflow() {
        assertThrows(IllegalArgumentException.class, () -> Series.of("label", "a").statistics());
        assertThrows(ArithmeticException.class,
                () -> Series.of("large", Long.MAX_VALUE, 1L).statistics());
    }

    private static BitSet bitSet(int... indexes) {
        BitSet bits = new BitSet();
        for (int index : indexes) bits.set(index);
        return bits;
    }
}