package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;
import java.util.BitSet;
import org.junit.jupiter.api.Test;

class SeriesExpressionTest {
    @Test void numericExpressionsPreserveTypesAndPropagateNulls() {
        BitSet nulls=new BitSet(); nulls.set(1);
        Series left=new Series("left",LongColumn.nullable(new long[]{4,0,9},nulls));
        Series right=Series.of("right",2L,3L,3L);
        Series sum=left.add(right);
        assertEquals(DataType.INT64,sum.dataType()); assertEquals(6L,sum.get(0)); assertNull(sum.get(1));
        assertEquals(27L,left.multiply(right).get(2));
        Series quotient=left.divide(right);
        assertEquals(DataType.FLOAT64,quotient.dataType()); assertEquals(2.0,(double)quotient.get(0),0.0); assertNull(quotient.get(1));
    }
    @Test void decimalArithmeticIsExactAndDivisionReturnsFloat64() {
        Series left = Series.of("left", new java.math.BigDecimal("0.1"),
                new java.math.BigDecimal("9007199254740993"));
        Series right = Series.of("right", new java.math.BigDecimal("0.2"),
                new java.math.BigDecimal("7"));
        Series sum = left.add(right);
        assertEquals(DataType.DECIMAL, sum.dataType());
        assertEquals(new java.math.BigDecimal("0.3"), sum.get(0));
        assertEquals(new java.math.BigDecimal("9007199254741000"), sum.get(1));
        assertEquals(new java.math.BigDecimal("0.02"), left.multiply(right).get(0));
        assertEquals(DataType.FLOAT64, left.divide(right).dataType());
        assertEquals(0.5, ((Number) left.divide(right).get(0)).doubleValue(), 0.0);
    }

    @Test void int64ArithmeticChecksOverflow() {
        assertThrows(ArithmeticException.class,()->Series.of("a",Long.MAX_VALUE).add(Series.of("b",1L)));
    }
    @Test void divisionUsesIeeeZeroSemantics() {
        Series result=Series.of("a",1.0,0.0).divide(Series.of("b",0.0,0.0));
        assertEquals(Double.POSITIVE_INFINITY,result.get(0)); assertTrue(Double.isNaN((double)result.get(1)));
    }
    @Test void comparisonsAreNullableAndTypeSafe() {
        BitSet nulls=new BitSet(); nulls.set(1);
        Series a=new Series("a",DoubleColumn.nullable(new double[]{2,0,4},nulls));
        BooleanColumn mask=a.greaterThan(Series.of("b",1.0,2.0,4.0));
        assertEquals(true,mask.getObject(0)); assertNull(mask.getObject(1)); assertEquals(false,mask.getObject(2));
        assertThrows(IllegalArgumentException.class,()->a.add(Series.of("x",1L,2L,3L)));
        assertThrows(IllegalArgumentException.class,()->a.add(Series.of("short",1.0)));
    }
    @Test void booleanLogicalKernelsCoverEveryThreeValuedCombination() {
        Boolean[] states = {Boolean.FALSE, Boolean.TRUE, null};
        for (Boolean leftValue : states) {
            for (Boolean rightValue : states) {
                BooleanColumn left = BooleanColumn.nullable(new Boolean[]{leftValue});
                BooleanColumn right = BooleanColumn.nullable(new Boolean[]{rightValue});
                Boolean expectedAnd = Boolean.FALSE.equals(leftValue) || Boolean.FALSE.equals(rightValue)
                        ? Boolean.FALSE
                        : leftValue != null && rightValue != null ? Boolean.TRUE : null;
                Boolean expectedOr = Boolean.TRUE.equals(leftValue) || Boolean.TRUE.equals(rightValue)
                        ? Boolean.TRUE
                        : leftValue != null && rightValue != null ? Boolean.FALSE : null;
                assertEquals(expectedAnd, left.and(right).getObject(0));
                assertEquals(expectedOr, left.or(right).getObject(0));
            }
        }
    }

    @Test void comparisonKernelsPreserveExactTypesAndNulls() {
        Series left = Series.of("left", Long.MIN_VALUE, 9_007_199_254_740_993L, Long.MAX_VALUE);
        Series right = Series.of("right", Long.MIN_VALUE + 1, 9_007_199_254_740_992L, Long.MAX_VALUE);
        BooleanColumn result = left.greaterThan(right);
        assertEquals(false, result.getObject(0));
        assertEquals(true, result.getObject(1));
        assertEquals(false, result.getObject(2));

        BitSet nulls = new BitSet();
        nulls.set(1);
        Series nullable = new Series("nullable", LongColumn.nullable(new long[]{1, 0, 3}, nulls));
        BooleanColumn nullableResult = nullable.lessThan(Series.of("bound", 2L, 2L, 2L));
        assertEquals(true, nullableResult.getObject(0));
        assertNull(nullableResult.getObject(1));
        assertFalse((Boolean) nullableResult.getObject(2));
    }

    @Test void booleanExpressionsFollowThreeValuedLogic() {
        BooleanColumn a=BooleanColumn.nullable(new Boolean[]{true,false,null,null});
        BooleanColumn b=BooleanColumn.nullable(new Boolean[]{null,null,false,true});
        BooleanColumn and=a.and(b), or=a.or(b);
        assertNull(and.getObject(0)); assertEquals(false,and.getObject(1)); assertEquals(false,and.getObject(2)); assertNull(and.getObject(3));
        assertEquals(true,or.getObject(0)); assertNull(or.getObject(1)); assertNull(or.getObject(2)); assertEquals(true,or.getObject(3));
        assertEquals(false,a.not().getObject(0)); assertNull(a.not().getObject(2));
    }


    @Test void primitiveNumericKernelsPreserveNullsAndArithmeticSemantics() {
        BitSet leftNulls = new BitSet();
        leftNulls.set(1);
        Series left = new Series("left", LongColumn.nullable(new long[]{8, 0, -6}, leftNulls));
        Series right = Series.of("right", 2L, 3L, 0L);

        Series added = left.add(right);
        assertEquals(10L, added.get(0));
        assertNull(added.get(1));
        assertEquals(-6L, left.subtract(right).get(2));
        assertEquals(0L, left.multiply(right).get(2));
        assertEquals(Double.NEGATIVE_INFINITY, ((Number) left.divide(right).get(2)).doubleValue());
        assertNull(left.divide(right).get(1));

        Series floating = Series.of("floating", 1.5, 2.5, 3.5);
        Series other = Series.of("other", 0.5, 2.0, 7.0);
        assertEquals(2.0, floating.add(other).get(0));
        assertEquals(1.0, floating.subtract(other).get(0));
        assertEquals(0.75, floating.multiply(other).get(0));
        assertEquals(3.0, floating.divide(other).get(0));

        Series decimal = Series.of("decimal", new java.math.BigDecimal("1.25"), null,
                new java.math.BigDecimal("9"));
        Series decimalOther = Series.of("other", new java.math.BigDecimal("0.25"),
                new java.math.BigDecimal("2"), new java.math.BigDecimal("3"));
        assertEquals(new java.math.BigDecimal("1.50"), decimal.add(decimalOther).get(0));
        assertNull(decimal.add(decimalOther).get(1));
        assertEquals(new java.math.BigDecimal("6"), decimal.subtract(decimalOther).get(2));
        assertEquals(new java.math.BigDecimal("27"), decimal.multiply(decimalOther).get(2));
        assertEquals(3.0, ((Number) decimal.divide(decimalOther).get(2)).doubleValue());
    }

    @Test void primitiveFloatComparisonsRetainDoubleOrdering() {
        Series left = Series.of("left", Double.NaN, Double.POSITIVE_INFINITY, -0.0d);
        Series right = Series.of("right", Double.POSITIVE_INFINITY, Double.MAX_VALUE, 0.0d);
        assertTrue((Boolean) left.greaterThan(right).getObject(0));
        assertTrue((Boolean) left.greaterThan(right).getObject(1));
        assertFalse((Boolean) left.equalTo(right).getObject(2));
    }

    @Test void decimalComparisonsUseNumericEqualityAcrossScales() {
        Series left = Series.of("left",
                new java.math.BigDecimal("1.0"),
                new java.math.BigDecimal("2.00"),
                new java.math.BigDecimal("3.0"));
        Series right = Series.of("right",
                new java.math.BigDecimal("1.00"),
                new java.math.BigDecimal("1.0"),
                new java.math.BigDecimal("4.00"));

        assertEquals(true, left.equalTo(right).getObject(0));
        assertEquals(false, left.equalTo(right).getObject(1));
        assertEquals(true, left.lessThan(right).getObject(2));
        assertEquals(false, left.greaterThan(right).getObject(0));
    }
}