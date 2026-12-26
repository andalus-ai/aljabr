package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import java.util.BitSet;
import org.junit.jupiter.api.Test;

class DataFrameRelationalTest {
    @Test
    void concatPreservesOrderTypesAndNulls() {
        BitSet nulls = new BitSet();
        nulls.set(1);
        DataFrame first = DataFrame.of(
                Series.of("id", 1L, 2L),
                new Series("score", DoubleColumn.nullable(new double[]{1.5, 0.0}, nulls)),
                Series.of("label", "one", "two"));
        DataFrame second = DataFrame.of(
                Series.of("id", 3L),
                Series.of("score", 3.5),
                Series.of("label", "three"));

        DataFrame result = DataFrame.concat(first, second);

        assertEquals(3, result.rowCount());
        assertEquals(first.columnNames(), result.columnNames());
        assertEquals(3L, result.row(2).get("id"));
        assertNull(result.row(1).get("score"));
        assertEquals("three", result.row(2).get("label"));
    }

    @Test
    void concatRejectsDifferentColumnOrderOrTypes() {
        DataFrame first = DataFrame.of(Series.of("id", 1L), Series.of("name", "a"));
        DataFrame reordered = DataFrame.of(Series.of("name", "b"), Series.of("id", 2L));
        DataFrame wrongType = DataFrame.of(Series.of("id", 2.0), Series.of("name", "b"));
        assertThrows(IllegalArgumentException.class, () -> DataFrame.concat(first, reordered));
        assertThrows(IllegalArgumentException.class, () -> DataFrame.concat(first, wrongType));
        assertThrows(IllegalArgumentException.class, DataFrame::concat);
    }

    @Test
    void leftJoinIsLeftMajorAndKeepsDuplicateMatches() {
        DataFrame left = DataFrame.of(
                Series.of("id", 1L, 2L, 3L),
                Series.of("name", "a", "b", "c"));
        DataFrame right = DataFrame.of(
                Series.of("id", 2L, 2L, 4L),
                Series.of("value", "x", "y", "z"));

        DataFrame result = left.join(right, JoinType.LEFT, "id");

        assertEquals(4, result.rowCount());
        assertEquals(1L, result.row(0).get("id"));
        assertNull(result.row(0).get("value"));
        assertEquals("b", result.row(1).get("name"));
        assertEquals("x", result.row(1).get("value"));
        assertEquals("y", result.row(2).get("value"));
        assertEquals(3L, result.row(3).get("id"));
    }

    @Test
    void fullOuterJoinCoalescesKeysAndAppendsUnmatchedRightRows() {
        DataFrame left = DataFrame.of(Series.of("id", 1L, 2L), Series.of("left_value", "a", "b"));
        DataFrame right = DataFrame.of(Series.of("id", 2L, 3L), Series.of("right_value", "x", "y"));

        DataFrame result = left.join(right, JoinType.FULL_OUTER, "id");

        assertEquals(3, result.rowCount());
        assertEquals(1L, result.row(0).get("id"));
        assertEquals(2L, result.row(1).get("id"));
        assertEquals(3L, result.row(2).get("id"));
        assertNull(result.row(0).get("right_value"));
        assertEquals("y", result.row(2).get("right_value"));
        assertNull(result.row(2).get("left_value"));
    }

    @Test
    void rightJoinIsRightMajorAndCoalescesKeys() {
        DataFrame left = DataFrame.of(Series.of("id", 1L, 2L), Series.of("left_value", "a", "b"));
        DataFrame right = DataFrame.of(Series.of("id", 3L, 2L), Series.of("right_value", "x", "y"));

        DataFrame result = left.join(right, JoinType.RIGHT, "id");

        assertEquals(2, result.rowCount());
        assertEquals(3L, result.row(0).get("id"));
        assertNull(result.row(0).get("left_value"));
        assertEquals(2L, result.row(1).get("id"));
        assertEquals("b", result.row(1).get("left_value"));
    }

    @Test
    void nullJoinKeysDoNotMatch() {
        BitSet nullKeys = new BitSet();
        nullKeys.set(1);
        DataFrame left = DataFrame.of(
                new Series("id", LongColumn.nullable(new long[]{1L, 0L}, nullKeys)),
                Series.of("label", "a", "b"));
        DataFrame right = DataFrame.of(Series.of("id", 0L), Series.of("value", "x"));

        DataFrame result = left.join(right, JoinType.LEFT, "id");

        assertEquals(2, result.rowCount());
        assertNull(result.row(1).get("value"));
    }

    @Test
    void supportsCompositeJoinKeysAndDisambiguatesRightColumns() {
        DataFrame left = DataFrame.of(
                Series.of("tenant", 1L, 1L),
                Series.of("id", 7L, 8L),
                Series.of("value", "left-a", "left-b"));
        DataFrame right = DataFrame.of(
                Series.of("tenant", 1L, 1L),
                Series.of("id", 8L, 7L),
                Series.of("value", "right-b", "right-a"));

        DataFrame result = left.join(right, JoinType.INNER, "tenant", "id");

        assertEquals(2, result.rowCount());
        assertEquals("left-a", result.row(0).get("value"));
        assertEquals("right-a", result.row(0).get("value_right"));
        assertEquals("right-b", result.row(1).get("value_right"));
    }

    @Test
    void rejectsInvalidJoinKeys() {
        DataFrame left = DataFrame.of(Series.of("id", 1L));
        DataFrame right = DataFrame.of(Series.of("id", 1.0));
        assertThrows(IllegalArgumentException.class, () -> left.join(right, JoinType.INNER, "id"));
        assertThrows(IllegalArgumentException.class, () -> left.join(right, JoinType.INNER));
        assertThrows(IllegalArgumentException.class, () -> left.join(right, JoinType.INNER, "missing"));
    }
    @Test
    void concatSupportsBooleanColumnsAndZeroColumnFrames() {
        DataFrame first = DataFrame.of(
                Series.of("flag", true, false),
                Series.of("id", 1L, 2L));
        DataFrame second = DataFrame.of(
                new Series("flag", BooleanColumn.nullable(new Boolean[]{null, true})),
                Series.of("id", 3L, 4L));
        DataFrame result = DataFrame.concat(first, second);
        assertEquals(4, result.rowCount());
        assertNull(result.row(2).get("flag"));
        assertTrue((boolean) result.row(3).get("flag"));

        DataFrame noColumns = DataFrame.empty();
        assertEquals(0, DataFrame.concat(noColumns, noColumns).rowCount());
    }

    @Test
    void rightJoinRetainsDuplicateMatchesInLeftInputOrder() {
        DataFrame left = DataFrame.of(Series.of("id", 2L, 2L), Series.of("left_value", "first", "second"));
        DataFrame right = DataFrame.of(Series.of("id", 2L));
        DataFrame result = left.join(right, JoinType.RIGHT, "id");
        assertEquals("first", result.row(0).get("left_value"));
        assertEquals("second", result.row(1).get("left_value"));
    }



    @Test
    void joinPreservesDuplicateMatchOrderAcrossPrimitiveBufferGrowth() {
        int rows = 257;
        long[] leftIds = new long[rows];
        long[] rightIds = new long[rows];
        long[] leftValues = new long[rows];
        for (int i = 0; i < rows; i++) {
            leftIds[i] = 7L;
            rightIds[i] = 7L;
            leftValues[i] = (long) i;
        }
        DataFrame left = DataFrame.of(Series.of("id", leftIds), Series.of("position", leftValues));
        DataFrame right = DataFrame.of(Series.of("id", rightIds));

        DataFrame leftJoin = left.join(right, JoinType.LEFT, "id");
        DataFrame rightJoin = left.join(right, JoinType.RIGHT, "id");

        assertEquals(rows * rows, leftJoin.rowCount());
        assertEquals(rows * rows, rightJoin.rowCount());
        assertEquals(0L, leftJoin.row(0).get("position"));
        assertEquals(1L, leftJoin.row(1).get("position"));
        assertEquals(0L, leftJoin.row(rows).get("position"));
        assertEquals(0L, rightJoin.row(0).get("position"));
        assertEquals(1L, rightJoin.row(1).get("position"));
        assertEquals(0L, rightJoin.row(rows).get("position"));
    }

    @Test
    void joinCopiesOnlyTheUsedPrefixOfOverAllocatedSelectionBuffers() {
        DataFrame left = DataFrame.of(
                Series.of("id", 1L, 2L, 3L, 4L),
                Series.of("left_value", "a", "b", "c", "d"));
        DataFrame right = DataFrame.of(
                Series.of("id", 2L, 4L, 5L),
                Series.of("right_value", "x", "y", "z"));

        DataFrame joined = left.join(right, JoinType.INNER, "id");

        assertEquals(2, joined.rowCount());
        assertEquals(2L, joined.row(0).get("id"));
        assertEquals("b", joined.row(0).get("left_value"));
        assertEquals("x", joined.row(0).get("right_value"));
        assertEquals(4L, joined.row(1).get("id"));
        assertEquals("d", joined.row(1).get("left_value"));
        assertEquals("y", joined.row(1).get("right_value"));
    }

    @Test
    void decimalJoinKeysMatchAcrossDifferentScales() {
        DataFrame left = DataFrame.of(
                Series.of("amount", new java.math.BigDecimal("1.0")),
                Series.of("left_value", "left"));
        DataFrame right = DataFrame.of(
                Series.of("amount", new java.math.BigDecimal("1.00")),
                Series.of("right_value", "right"));

        DataFrame joined = left.join(right, JoinType.INNER, "amount");

        assertEquals(1, joined.rowCount());
        assertEquals("left", joined.row(0).get("left_value"));
        assertEquals("right", joined.row(0).get("right_value"));
    }

}
