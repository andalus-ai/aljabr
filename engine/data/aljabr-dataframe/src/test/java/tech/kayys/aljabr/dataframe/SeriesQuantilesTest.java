package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import java.util.BitSet;
import java.util.List;
import org.junit.jupiter.api.Test;

class SeriesQuantilesTest {
    @Test
    void computesLinearQuantilesAndMedianForIntegerSeries() {
        Series series = Series.of("value", 1L, 2L, 3L, 4L);

        assertEquals(Long.valueOf(1L), series.quantile(0.0).orElseThrow());
        assertEquals(2.5, series.median().orElseThrow().doubleValue(), 0.0);
        assertEquals(3.25, series.quantile(0.75).orElseThrow().doubleValue(), 0.0);
        assertEquals(Long.valueOf(4L), series.quantile(1.0).orElseThrow());
    }

    @Test
    void preservesExactLargeIntegerObservationsAtExactRanks() {
        long value = 9_007_199_254_740_993L;
        Series series = Series.of("id", value, value + 2L, value + 4L);

        assertEquals(Long.valueOf(value), series.quantile(0.0).orElseThrow());
        assertEquals(Long.valueOf(value + 2L), series.median().orElseThrow());
        assertEquals(Long.valueOf(value + 4L), series.quantile(1.0).orElseThrow());
    }

    @Test
    void excludesNullsAndReturnsEmptyForEmptyOrAllNullSeries() {
        BitSet nulls = new BitSet();
        nulls.set(1);
        Series nullable = new Series("value", LongColumn.nullable(new long[]{2L, 0L, 6L}, nulls));
        Series allNull = new Series("missing", LongColumn.nullable(new long[]{0L, 0L}, bitSet(0, 1)));

        assertEquals(4.0, nullable.median().orElseThrow().doubleValue(), 0.0);
        assertTrue(Series.of("empty", new double[0]).median().isEmpty());
        assertTrue(allNull.quantile(0.25).isEmpty());
    }

    @Test
    void interpolatesFloatingPointValuesAndUsesDoubleOrderingForNan() {
        Series values = Series.of("value", 1.0, 3.0, 5.0, 7.0);
        assertEquals(4.0, values.quantile(0.5).orElseThrow().doubleValue(), 0.0);
        assertEquals(1.75, values.quantile(0.125).orElseThrow().doubleValue(), 0.0);

        Series withNan = Series.of("value", Double.NaN, 1.0, 3.0);
        assertTrue(Double.isNaN(withNan.quantile(1.0).orElseThrow().doubleValue()));
    }

    @Test
    void computesMultipleQuantilesWithInputOrderAndRetainsDuplicates() {
        Series series = Series.of("values", 1L, 3L, 5L, 7L);

        var results = series.quantiles(0.75, 0.0, 0.75, 1.0);

        assertEquals(4, results.size());
        assertEquals(5.5, results.get(0).orElseThrow().doubleValue(), 0.0);
        assertEquals(Long.valueOf(1L), results.get(1).orElseThrow());
        assertEquals(results.get(0), results.get(2));
        assertEquals(Long.valueOf(7L), results.get(3).orElseThrow());
    }

    @Test
    void computesDecimalQuantilesWithoutConvertingThroughDouble() {
        Series values = Series.of("amount", new java.math.BigDecimal("9007199254740993.00"),
                new java.math.BigDecimal("9007199254740995.00"));
        assertEquals(new java.math.BigDecimal("9007199254740993.00"),
                values.quantile(0.0).orElseThrow());
        assertEquals(new java.math.BigDecimal("9007199254740994.000"),
                values.quantile(0.5).orElseThrow());
        assertEquals(new java.math.BigDecimal("9007199254740995.00"),
                values.quantile(1.0).orElseThrow());
    }

    @Test
    void validatesEveryProbabilityBeforeReturningBatchResults() {
        Series series = Series.of("values", 1.0, 2.0);
        assertThrows(IllegalArgumentException.class, () -> series.quantiles(0.5, Double.NaN));
        assertEquals(List.of(), series.quantiles());
    }

    @Test
    void rejectsInvalidProbabilitiesAndNonNumericSeries() {
        Series values = Series.of("value", 1L, 2L);
        assertThrows(IllegalArgumentException.class, () -> values.quantile(-0.01));
        assertThrows(IllegalArgumentException.class, () -> values.quantile(1.01));
        assertThrows(IllegalArgumentException.class, () -> values.quantile(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> values.quantile(Double.POSITIVE_INFINITY));
        assertThrows(IllegalArgumentException.class, () -> Series.of("label", "a").median());
    }

    private static BitSet bitSet(int... indexes) {
        BitSet bits = new BitSet();
        for (int index : indexes) bits.set(index);
        return bits;
    }
}
