package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import java.math.BigDecimal;
import java.util.BitSet;
import org.junit.jupiter.api.Test;

class ColumnOpsTest {
    @Test
    void takeNullableCopiesPrimitiveAndReferenceColumnsWithoutBoxedReads() {
        BitSet longNulls = new BitSet();
        longNulls.set(1);
        LongColumn longs = LongColumn.nullable(
                new long[]{Long.MIN_VALUE, 0L, Long.MAX_VALUE}, longNulls);
        LongColumn selectedLongs = (LongColumn) ColumnOps.takeNullable(longs, new int[]{2, 1, -1, 0});
        assertEquals(Long.MAX_VALUE, selectedLongs.getLong(0));
        assertTrue(selectedLongs.isNull(1));
        assertTrue(selectedLongs.isNull(2));
        assertEquals(Long.MIN_VALUE, selectedLongs.getLong(3));

        BitSet doubleNulls = new BitSet();
        doubleNulls.set(1);
        DoubleColumn doubles = DoubleColumn.nullable(
                new double[]{Double.NaN, 0.0d, -0.0d}, doubleNulls);
        DoubleColumn selectedDoubles = (DoubleColumn) ColumnOps.takeNullable(doubles, new int[]{2, 1, 0});
        assertEquals(Double.doubleToRawLongBits(-0.0d),
                Double.doubleToRawLongBits(selectedDoubles.getDouble(0)));
        assertTrue(selectedDoubles.isNull(1));
        assertTrue(Double.isNaN(selectedDoubles.getDouble(2)));

        DecimalColumn decimals = DecimalColumn.nullable(new BigDecimal[]{
                new BigDecimal("1.00"), null, new BigDecimal("3.5")});
        DecimalColumn selectedDecimals = (DecimalColumn) ColumnOps.takeNullable(decimals, new int[]{2, 1, 0});
        assertEquals(new BigDecimal("3.5"), selectedDecimals.getDecimal(0));
        assertTrue(selectedDecimals.isNull(1));
        assertEquals(new BigDecimal("1.00"), selectedDecimals.getDecimal(2));

        BooleanColumn booleans = BooleanColumn.nullable(new Boolean[]{true, null, false});
        BooleanColumn selectedBooleans = (BooleanColumn) ColumnOps.takeNullable(booleans, new int[]{2, 1, 0, -1});
        assertFalse(selectedBooleans.getBoolean(0));
        assertTrue(selectedBooleans.isNull(1));
        assertTrue(selectedBooleans.getBoolean(2));
        assertTrue(selectedBooleans.isNull(3));
    }

    @Test
    void takeCoalescedUsesPrimitiveReadsAndPreservesSelectedSideNulls() {
        BitSet leftNulls = new BitSet();
        leftNulls.set(1);
        LongColumn left = LongColumn.nullable(new long[]{Long.MAX_VALUE, 0L}, leftNulls);
        LongColumn right = LongColumn.of(10L, 20L, 30L);

        LongColumn result = (LongColumn) ColumnOps.takeCoalesced(
                left, right, new int[]{0, -1, 1, -1}, new int[]{2, 0, 2, 1});

        assertEquals(Long.MAX_VALUE, result.getLong(0));
        assertEquals(10L, result.getLong(1));
        assertTrue(result.isNull(2));
        assertEquals(20L, result.getLong(3));

        DoubleColumn leftDoubles = DoubleColumn.of(-0.0d);
        DoubleColumn rightDoubles = DoubleColumn.of(Double.POSITIVE_INFINITY);
        DoubleColumn doubles = (DoubleColumn) ColumnOps.takeCoalesced(
                leftDoubles, rightDoubles, new int[]{0, -1}, new int[]{0, 0});
        assertEquals(Double.doubleToRawLongBits(-0.0d),
                Double.doubleToRawLongBits(doubles.getDouble(0)));
        assertEquals(Double.POSITIVE_INFINITY, doubles.getDouble(1));

        BooleanColumn leftBooleans = BooleanColumn.nullable(new Boolean[]{true, null});
        BooleanColumn rightBooleans = BooleanColumn.nullable(new Boolean[]{false, true});
        BooleanColumn booleans = (BooleanColumn) ColumnOps.takeCoalesced(
                leftBooleans, rightBooleans, new int[]{0, -1, 1}, new int[]{0, 1, 0});
        assertTrue(booleans.getBoolean(0));
        assertTrue(booleans.getBoolean(1));
        assertTrue(booleans.isNull(2));

        DecimalColumn leftDecimals = DecimalColumn.of(new BigDecimal("2.00"));
        DecimalColumn rightDecimals = DecimalColumn.of(new BigDecimal("4.0"));
        DecimalColumn decimals = (DecimalColumn) ColumnOps.takeCoalesced(
                leftDecimals, rightDecimals, new int[]{-1, 0}, new int[]{0, 0});
        assertEquals(new BigDecimal("4.0"), decimals.getDecimal(0));
        assertEquals(new BigDecimal("2.00"), decimals.getDecimal(1));
    }

    @Test
    void nullableAndCoalescedSelectionRejectOutOfRangeIndexes() {
        LongColumn values = LongColumn.of(1L, 2L);
        assertThrows(IndexOutOfBoundsException.class,
                () -> ColumnOps.takeNullable(values, new int[]{2}));
        assertThrows(IndexOutOfBoundsException.class,
                () -> ColumnOps.takeCoalesced(values, values, new int[]{-1}, new int[]{2}));
    }

    @Test
    void coalescedSelectionRejectsMismatchedTypes() {
        assertThrows(IllegalArgumentException.class,
                () -> ColumnOps.takeCoalesced(LongColumn.of(1L), DoubleColumn.of(1.0),
                        new int[]{0}, new int[]{0}));
    }
}
