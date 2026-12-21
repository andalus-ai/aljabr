package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import java.util.BitSet;
import org.junit.jupiter.api.Test;

class DataFrameStatisticsTest {
    @Test
    void describesNumericColumnsInSourceOrderAndSkipsNonNumericColumns() {
        DataFrame frame = DataFrame.of(
                Series.of("label", "a", "b", "c"),
                Series.of("count", 2L, 4L, 6L),
                Series.of("score", 0.5, 1.5, 2.5),
                Series.of("active", true, false, true));

        DataFrameStatistics stats = frame.describe();

        assertEquals(java.util.List.of("count", "score"), java.util.List.copyOf(stats.columnNames()));
        assertEquals(3L, stats.column("count").count());
        assertEquals(12L, stats.column("count").sum().orElseThrow().longValue());
        assertEquals(1.5, stats.column("score").mean().orElseThrow(), 0.0);
    }

    @Test
    void preservesExactInt64ValuesBeyondDoublePrecision() {
        long first = 9_007_199_254_740_993L;
        DataFrame frame = DataFrame.of(Series.of("id", first, first + 2));

        SeriesStatistics stats = frame.describe().column("id");

        assertEquals(Long.valueOf(first), stats.min().orElseThrow());
        assertEquals(Long.valueOf(first + 2), stats.max().orElseThrow());
        assertEquals(Long.valueOf(Math.addExact(first, first + 2)), stats.sum().orElseThrow());
    }

    @Test
    void supportsExplicitColumnSelectionAndPreservesRequestedOrder() {
        DataFrame frame = DataFrame.of(
                Series.of("first", 1.0, 2.0),
                Series.of("second", 3L, 4L),
                Series.of("label", "x", "y"));

        DataFrameStatistics stats = frame.describe("second", "first");

        assertEquals(java.util.List.of("second", "first"), java.util.List.copyOf(stats.columnNames()));
        assertThrows(IllegalArgumentException.class, () -> frame.describe("label"));
        assertThrows(IllegalArgumentException.class, () -> frame.describe("missing"));
        assertThrows(IllegalArgumentException.class, () -> frame.describe("first", "first"));
    }

    @Test
    void describesDecimalColumnsAndPreservesExactSums() {
        DataFrame frame = DataFrame.of(
                Series.of("amount", new java.math.BigDecimal("0.1"),
                        new java.math.BigDecimal("0.2"), new java.math.BigDecimal("0.3")));
        DataFrameStatistics stats = frame.describe();
        assertEquals(java.util.List.of("amount"), java.util.List.copyOf(stats.columnNames()));
        assertEquals(new java.math.BigDecimal("0.6"), stats.column("amount").sum().orElseThrow());
    }

    @Test
    void keepsEmptyAndAllNullNumericColumnsInTheSummary() {
        BitSet nulls = new BitSet();
        nulls.set(0, 2);
        DataFrame emptyFrame = DataFrame.of(Series.of("empty", new long[0]));
        DataFrame allNullFrame = DataFrame.of(
                new Series("missing", LongColumn.nullable(new long[]{0L, 0L}, nulls)));

        assertEquals(0L, emptyFrame.describe().column("empty").count());
        assertEquals(0L, emptyFrame.describe().column("empty").nullCount());
        assertEquals(2L, allNullFrame.describe().column("missing").nullCount());
        assertTrue(allNullFrame.describe().column("missing").sum().isEmpty());
    }

    @Test
    void emptyOrNonNumericFramesProduceAnEmptySummary() {
        assertTrue(DataFrame.empty().describe().isEmpty());
        assertTrue(DataFrame.of(Series.of("label", "x", "y")).describe().isEmpty());
    }
}
