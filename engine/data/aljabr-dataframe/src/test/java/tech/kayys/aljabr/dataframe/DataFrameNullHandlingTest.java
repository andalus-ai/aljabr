package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class DataFrameNullHandlingTest {
    @Test
    void nullMasksAreUsableForFiltering() {
        DataFrame frame = DataFrame.of(
                Series.of("id", 1L, 2L, 3L),
                Series.of("label", "a", null, "c"));
        assertEquals(BooleanColumn.class, frame.isNull("label").getClass());
        assertTrue(frame.isNull("label").getBoolean(1));
        assertFalse(frame.isNotNull("label").getBoolean(1));
        DataFrame present = frame.filter(frame.isNotNull("label"));
        assertEquals(2, present.rowCount());
        assertEquals(3L, present.row(1).get("id"));
    }

    @Test
    void booleanMasksAndTransformationsStayBitPacked() {
        BooleanColumn source = BooleanColumn.nullable(new Boolean[]{true, false, null, true});
        BooleanColumn inverted = source.not();
        assertTrue(inverted.getBoolean(0) == false);
        assertTrue(inverted.getBoolean(1));
        assertTrue(inverted.isNull(2));
        assertFalse(inverted.getBoolean(3));

        DataFrame frame = DataFrame.of(new Series("flag", source));
        DataFrame selected = frame.filter(frame.isNotNull("flag"));
        assertEquals(3, selected.rowCount());
        assertEquals(BooleanColumn.class, selected.column("flag").values().getClass());
        assertEquals(BooleanColumn.class,
                DataFrame.concat(frame, frame).column("flag").values().getClass());
    }

    @Test
    void dropNullsDefaultsToAllColumnsAndSupportsSubset() {
        DataFrame frame = DataFrame.of(
                Series.of("id", 1L, 2L, 3L),
                Series.of("a", "x", null, "z"),
                Series.of("b", "p", "q", null));
        DataFrame all = frame.dropNulls();
        assertEquals(1, all.rowCount());
        assertEquals(1L, all.row(0).get("id"));
        DataFrame subset = frame.dropNulls("a");
        assertEquals(2, subset.rowCount());
        assertEquals(3L, subset.row(1).get("id"));
    }

    @Test
    void fillNullPreservesPrimitiveTypeAndColumnPosition() {
        DataFrame frame = DataFrame.of(
                Series.of("id", 1L, 2L),
                new Series("score", DoubleColumn.from(new Double[]{1.5, null})),
                Series.of("label", "a", "b"));
        DataFrame filled = frame.fillNull("score", 0.0);
        assertEquals(frame.columnNames(), filled.columnNames());
        assertEquals(DataType.FLOAT64, filled.column("score").dataType());
        assertEquals(0.0, filled.row(1).get("score"));
        assertEquals(1.5, filled.row(0).get("score"));
        assertTrue(frame.column("score").isNull(1));
    }

    @Test
    void replaceSupportsNullTargetsAndNullReplacements() {
        DataFrame frame = DataFrame.of(Series.of("label", "a", null, "b", "a"));
        DataFrame filled = frame.replace("label", null, "missing");
        assertEquals("missing", filled.row(1).get("label"));
        DataFrame nulled = filled.replace("label", "a", null);
        assertNull(nulled.row(0).get("label"));
        assertNull(nulled.row(3).get("label"));
    }

    @Test
    void replacementsRejectWrongTypesEvenForEmptyOrUnmatchedColumns() {
        DataFrame empty = DataFrame.of(Series.of("id", new long[0]));
        assertThrows(IllegalArgumentException.class, () -> empty.fillNull("id", 1));
        DataFrame frame = DataFrame.of(Series.of("id", 1L));
        assertThrows(IllegalArgumentException.class, () -> frame.replace("id", 99L, 2));
        assertThrows(IllegalArgumentException.class, () -> frame.replace("id", "1", 2L));
    }

    @Test
    void nullOperationsValidateSubsetsAndHandleEmptyFrames() {
        DataFrame frame = DataFrame.of(Series.of("id", 1L, 2L));
        assertEquals(2, frame.dropNulls().rowCount());
        assertEquals(2, frame.dropNulls(new String[0]).rowCount());
        assertThrows(IllegalArgumentException.class, () -> frame.dropNulls("missing"));
        assertThrows(IllegalArgumentException.class, () -> frame.dropNulls("id", "id"));
        assertEquals(0, DataFrame.of(Series.of("id", new long[0])).dropNulls().rowCount());
    }

    @Test
    void decimalReplacementUsesNumericEqualityAcrossScales() {
        DataFrame frame = DataFrame.of(Series.of("amount",
                new java.math.BigDecimal("1.00"),
                new java.math.BigDecimal("2.0")));

        DataFrame replaced = frame.replace("amount",
                new java.math.BigDecimal("1.0"), new java.math.BigDecimal("9.0"));

        assertEquals(new java.math.BigDecimal("9.0"), replaced.row(0).get("amount"));
        assertEquals(new java.math.BigDecimal("2.0"), replaced.row(1).get("amount"));
    }

}
