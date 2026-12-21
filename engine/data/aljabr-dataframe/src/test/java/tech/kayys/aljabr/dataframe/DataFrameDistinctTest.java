package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class DataFrameDistinctTest {
    @Test
    void distinctRetainsFirstOccurrenceAndInputOrder() {
        DataFrame frame = DataFrame.of(
                Series.of("id", 1L, 2L, 2L, 3L),
                Series.of("label", "first", "second", "second", "duplicate"));
        DataFrame result = frame.distinct();
        assertEquals(3, result.rowCount());
        assertEquals("first", result.row(0).get("label"));
        assertEquals("second", result.row(1).get("label"));
        assertEquals("duplicate", result.row(2).get("label"));
    }

    @Test
    void dropDuplicatesSupportsCompositeKeysAndPreservesEntireFirstRow() {
        DataFrame frame = DataFrame.of(
                Series.of("tenant", 1L, 1L, 1L, 2L),
                Series.of("id", 7L, 7L, 8L, 7L),
                Series.of("payload", "first", "later", "other", "tenant-two"));
        DataFrame result = frame.dropDuplicates("tenant", "id");
        assertEquals(3, result.rowCount());
        assertEquals("first", result.row(0).get("payload"));
        assertEquals("other", result.row(1).get("payload"));
        assertEquals("tenant-two", result.row(2).get("payload"));
    }

    @Test
    void nullsAreValidDistinctKeys() {
        DataFrame frame = DataFrame.of(Series.of("label", "a", "a", null, null, "b"));
        DataFrame result = frame.distinct();
        assertEquals(3, result.rowCount());
        assertEquals("a", result.row(0).get("label"));
        assertNull(result.row(1).get("label"));
        assertEquals("b", result.row(2).get("label"));
    }

    @Test
    void valueCountsIncludesNullAndPreservesFirstSeenOrder() {
        DataFrame frame = DataFrame.of(Series.of("label", "x", null, "x", "y", null, "x"));
        DataFrame result = frame.valueCounts("label");
        assertEquals(3, result.rowCount());
        assertEquals("x", result.row(0).get("value"));
        assertEquals(3L, result.row(0).get("count"));
        assertNull(result.row(1).get("value"));
        assertEquals(2L, result.row(1).get("count"));
        assertEquals("y", result.row(2).get("value"));
        assertEquals(1L, result.row(2).get("count"));
    }

    @Test
    void valueCountsPreservesPrimitiveLogicalType() {
        DataFrame frame = DataFrame.of(Series.of("score", 2.5, 2.5, 1.0));
        DataFrame counts = frame.valueCounts("score");
        assertEquals(DataType.FLOAT64, counts.column("value").dataType());
        assertEquals(2.5, counts.row(0).get("value"));
        assertEquals(2L, counts.row(0).get("count"));
    }

    @Test
    void emptyInputAndInvalidKeysAreHandled() {
        DataFrame empty = DataFrame.of(Series.of("id", new long[0]));
        assertEquals(0, empty.distinct().rowCount());
        assertEquals(0, empty.valueCounts("id").rowCount());
        DataFrame frame = DataFrame.of(Series.of("id", 1L));
        assertThrows(IllegalArgumentException.class, () -> frame.dropDuplicates("missing"));
        assertThrows(IllegalArgumentException.class, () -> frame.dropDuplicates("id", "id"));
    }

    @Test
    void decimalScaleDoesNotAffectDistinctAndValueCounts() {
        DataFrame frame = DataFrame.of(Series.of("amount",
                new java.math.BigDecimal("1.0"),
                new java.math.BigDecimal("1.00"),
                new java.math.BigDecimal("2.0")));

        DataFrame distinct = frame.distinct();
        assertEquals(2, distinct.rowCount());
        assertEquals(new java.math.BigDecimal("1.0"), distinct.row(0).get("amount"));
        DataFrame counts = frame.valueCounts("amount");
        assertEquals(2, counts.rowCount());
        assertEquals(2L, counts.row(0).get("count"));
        assertEquals(1L, counts.row(1).get("count"));
    }

}
