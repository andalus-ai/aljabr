package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import java.util.BitSet;
import java.util.List;
import org.junit.jupiter.api.Test;

class GroupedDataFrameTest {
    @Test
    void groupsMultipleKeysInFirstSeenOrderAndIncludesNullKeys() {
        DataFrame frame = DataFrame.of(
                Series.of("region", "west", "east", "west", null, "west"),
                Series.of("kind", "a", "a", "b", "a", "a"),
                Series.of("amount", 10L, 20L, 30L, 40L, 50L));

        DataFrame grouped = frame.groupBy("region", "kind").countRows();

        assertEquals(4, grouped.rowCount());
        assertEquals("west", grouped.row(0).get("region"));
        assertEquals("east", grouped.row(1).get("region"));
        assertEquals("b", grouped.row(2).get("kind"));
        assertNull(grouped.row(3).get("region"));
        assertEquals(1L, grouped.row(3).get("row_count"));
    }

    @Test
    void aggregatesIgnoreNullsAndKeepAllNullResultsNull() {
        BitSet nulls = new BitSet();
        nulls.set(1);
        nulls.set(2);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "b"),
                new Series("value", LongColumn.nullable(new long[]{5, 0, 0}, nulls)));

        DataFrame sums = frame.groupBy("group").sum("value");
        assertEquals(5L, sums.row(0).get("value_sum"));
        assertNull(sums.row(1).get("value_sum"));

        DataFrame means = frame.groupBy("group").mean("value");
        assertEquals(5.0, (double) means.row(0).get("value_mean"), 0.0);
        assertNull(means.row(1).get("value_mean"));

        DataFrame counts = frame.groupBy("group").count("value");
        assertEquals(1L, counts.row(0).get("value_count"));
        assertEquals(0L, counts.row(1).get("value_count"));
    }

    @Test
    void floatingPointAggregationUsesCompensatedAccumulation() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a"),
                Series.of("value", 1.0e16, 1.0, -1.0e16));

        assertEquals(1.0, (double) frame.groupBy("group").sum("value").row(0).get("value_sum"), 0.0);
    }

    @Test
    void int64SumDetectsOverflow() {
        DataFrame frame = DataFrame.of(Series.of("group", "a", "a"),
                Series.of("value", Long.MAX_VALUE, 1L));
        assertThrows(ArithmeticException.class, () -> frame.groupBy("group").sum("value"));
    }

    @Test
    void computesGroupedQuantilesAndUsesFloat64WhenAnyGroupInterpolates() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b", "b"),
                Series.of("value", 1L, 3L, 5L, 10L, 20L));

        DataFrame result = frame.groupBy("group").quantile("value", 0.5);

        assertEquals(DataType.FLOAT64, result.column("value_quantile").dataType());
        assertEquals("a", result.row(0).get("group"));
        assertEquals(3.0, (double) result.row(0).get("value_quantile"), 0.0);
        assertEquals("b", result.row(1).get("group"));
        assertEquals(15.0, (double) result.row(1).get("value_quantile"), 0.0);
    }

    @Test
    void preservesInt64WhenEveryGroupedQuantileIsAnObservedValue() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b", "b", "b"),
                Series.of("value", 1L, 3L, 5L, 10L, 20L, 30L));

        DataFrame result = frame.groupBy("group").median("value");

        assertEquals(DataType.INT64, result.column("value_median").dataType());
        assertEquals(3L, result.row(0).get("value_median"));
        assertEquals(20L, result.row(1).get("value_median"));
    }

    @Test
    void groupedQuantileExcludesNullsAndKeepsAllNullGroupsNull() {
        BitSet nulls = new BitSet();
        nulls.set(1);
        nulls.set(2);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "b"),
                new Series("value", LongColumn.nullable(new long[]{7L, 0L, 0L}, nulls)));

        DataFrame result = frame.groupBy("group").median("value");

        assertEquals(7L, result.row(0).get("value_median"));
        assertNull(result.row(1).get("value_median"));
    }

    @Test
    void computesSeveralGroupedQuantilesWithOneResultColumnPerProbability() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b", "b", "b"),
                Series.of("value", 1L, 3L, 5L, 10L, 20L, 30L));

        DataFrame result = frame.groupBy("group").quantiles("value", 0.9, 0.5);

        assertEquals(List.of("group", "value_quantile_0.9", "value_quantile_0.5"), result.columnNames());
        assertEquals(DataType.FLOAT64, result.column("value_quantile_0.9").dataType());
        assertEquals(DataType.INT64, result.column("value_quantile_0.5").dataType());
        assertEquals(4.6, (double) result.row(0).get("value_quantile_0.9"), 1e-12);
        assertEquals(28.0, (double) result.row(1).get("value_quantile_0.9"), 0.0);
        assertEquals(3L, result.row(0).get("value_quantile_0.5"));
        assertEquals(20L, result.row(1).get("value_quantile_0.5"));
    }

    @Test
    void groupedQuantilesRejectEmptyDuplicateAndInvalidProbabilitySets() {
        DataFrame frame = DataFrame.of(Series.of("group", "a"), Series.of("value", 1L));
        var grouped = frame.groupBy("group");

        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value"));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value", 0.5, 0.5));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value", Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value", -0.1));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value", 1.1));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("group", 0.5));
    }

    @Test
    void allNullFloatGroupsRetainFloat64ResultType() {
        BitSet nulls = new BitSet();
        nulls.set(0, 2);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "b"),
                new Series("value", DoubleColumn.nullable(new double[]{0.0, 0.0}, nulls)));

        DataFrame result = frame.groupBy("group").median("value");

        assertEquals(DataType.FLOAT64, result.column("value_median").dataType());
        assertNull(result.row(0).get("value_median"));
        assertNull(result.row(1).get("value_median"));
    }

    @Test
    void rejectsInvalidGroupedQuantileProbabilityAndNonNumericColumn() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a"),
                Series.of("label", "x"));
        var grouped = frame.groupBy("group");

        assertThrows(IllegalArgumentException.class, () -> grouped.quantile("label", 0.5));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantile("label", Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantile("label", -0.1));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantile("label", 1.1));
    }

    @Test
    void emptyInputProducesEmptyGroupedResult() {
        DataFrame frame = DataFrame.of(
                Series.of("group", new String[0]),
                Series.of("value", new long[0]));
        assertEquals(0, frame.groupBy("group").countRows().rowCount());
    }

    @Test
    void rejectsInvalidKeysAndNonNumericAggregates() {
        DataFrame frame = DataFrame.of(Series.of("group", "a"), Series.of("label", "x"));
        assertThrows(IllegalArgumentException.class, frame::groupBy);
        assertThrows(IllegalArgumentException.class, () -> frame.groupBy("missing"));
        assertThrows(IllegalArgumentException.class, () -> frame.groupBy("group", "group"));
        assertThrows(IllegalArgumentException.class, () -> frame.groupBy("group").sum("label"));
    }
}
