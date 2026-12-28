package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import java.util.BitSet;
import java.util.List;
import org.junit.jupiter.api.Test;

class DataFramePercentilesTest {
    @Test
    void computesRequestedPercentilesForNumericColumnsInSourceOrder() {
        DataFrame frame = DataFrame.of(
                Series.of("label", "a", "b", "c", "d"),
                Series.of("latency", 10L, 20L, 30L, 40L),
                Series.of("score", 1.0, 2.0, 3.0, 4.0));

        DataFramePercentiles result = frame.percentiles(0.95, 0.50, 0.0, 1.0);

        assertEquals(List.of("latency", "score"), result.columnNames());
        assertEquals(List.of(0.95, 0.50, 0.0, 1.0), result.probabilities());
        assertEquals(38.5, result.quantile("latency", 0.95).orElseThrow().doubleValue(), 1e-12);
        assertEquals(25.0, result.quantile("latency", 0.50).orElseThrow().doubleValue(), 0.0);
        assertEquals(3.85, result.quantile("score", 0.95).orElseThrow().doubleValue(), 1e-12);
    }

    @Test
    void explicitSelectionPreservesRequestedOrderAndExactIntegerObservations() {
        long first = 9_007_199_254_740_993L;
        DataFrame frame = DataFrame.of(
                Series.of("a", first, first + 2),
                Series.of("b", 1.0, 3.0));

        DataFramePercentiles result = frame.percentiles(new String[]{"b", "a"}, 0.0, 1.0);

        assertEquals(List.of("b", "a"), result.columnNames());
        assertEquals(Long.valueOf(first), result.quantile("a", 0.0).orElseThrow());
        assertEquals(Long.valueOf(first + 2), result.quantile("a", 1.0).orElseThrow());
    }

    @Test
    void interpolatesLargeInt64ValuesWithoutLosingIntegerPrecision() {
        long lower = 9_223_372_036_854_775_000L;
        long upper = lower + 2L;
        DataFramePercentiles result = DataFrame.of(Series.of("value", lower, upper)).percentiles(0.5);

        assertEquals(new java.math.BigDecimal("9223372036854775001.0"),
                result.quantile("value", 0.5).orElseThrow());
    }

    @Test
    void computesPercentilesForDecimalColumns() {
        DataFrame frame = DataFrame.of(Series.of("amount",
                new java.math.BigDecimal("9007199254740993.00"),
                new java.math.BigDecimal("9007199254740995.00")));
        DataFramePercentiles result = frame.percentiles(0.0, 0.5, 1.0);
        assertEquals(new java.math.BigDecimal("9007199254740994.000"),
                result.quantile("amount", 0.5).orElseThrow());
    }

    @Test
    void excludesNullsAndRetainsEmptyAndAllNullColumns() {
        BitSet nulls = new BitSet();
        nulls.set(0, 2);
        DataFrame frame = DataFrame.of(
                new Series("missing", LongColumn.nullable(new long[]{0L, 0L}, nulls)));

        DataFramePercentiles result = frame.percentiles(0.5);

        assertEquals(List.of("missing"), result.columnNames());
        assertTrue(result.quantile("missing", 0.5).isEmpty());

        DataFrame empty = DataFrame.of(Series.of("empty", new double[0]));
        DataFramePercentiles emptyResult = empty.percentiles(0.5);
        assertEquals(List.of("empty"), emptyResult.columnNames());
        assertTrue(emptyResult.quantile("empty", 0.5).isEmpty());
    }

    @Test
    void rejectsInvalidProbabilitiesSelectionsAndDuplicateInputs() {
        DataFrame frame = DataFrame.of(
                Series.of("number", 1L, 2L),
                Series.of("label", "a", "b"));

        assertThrows(IllegalArgumentException.class, () -> frame.percentiles());
        assertThrows(IllegalArgumentException.class, () -> frame.percentiles(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> frame.percentiles(Double.POSITIVE_INFINITY));
        assertThrows(IllegalArgumentException.class, () -> frame.percentiles(-0.1));
        assertThrows(IllegalArgumentException.class, () -> frame.percentiles(1.1));
        assertThrows(IllegalArgumentException.class, () -> frame.percentiles(0.5, 0.5));
        assertThrows(IllegalArgumentException.class, () -> frame.percentiles(new String[]{"label"}, 0.5));
        assertThrows(IllegalArgumentException.class, () -> frame.percentiles(new String[]{"number", "number"}, 0.5));
        assertThrows(IllegalArgumentException.class, () -> frame.percentiles(new String[]{"missing"}, 0.5));
    }

    @Test
    void resultIsImmutableAndRejectsUnrequestedProbability() {
        DataFramePercentiles result = DataFrame.of(Series.of("x", 1L, 2L)).percentiles(0.5);

        assertThrows(UnsupportedOperationException.class, () -> result.columns().clear());
        assertThrows(UnsupportedOperationException.class, () -> result.column("x").clear());
        assertThrows(IllegalArgumentException.class, () -> result.quantile("x", 0.9));
    }
}
