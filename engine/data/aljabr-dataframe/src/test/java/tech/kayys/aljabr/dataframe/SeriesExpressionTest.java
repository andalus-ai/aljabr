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
        assertEquals(12L,left.multiply(right).get(2));
        Series quotient=left.divide(right);
        assertEquals(DataType.FLOAT64,quotient.dataType()); assertEquals(2.0,(double)quotient.get(0),0.0); assertNull(quotient.get(1));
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
    @Test void booleanExpressionsFollowThreeValuedLogic() {
        BooleanColumn a=BooleanColumn.nullable(new Boolean[]{true,false,null,null});
        BooleanColumn b=BooleanColumn.nullable(new Boolean[]{null,null,false,true});
        BooleanColumn and=a.and(b), or=a.or(b);
        assertNull(and.getObject(0)); assertEquals(false,and.getObject(1)); assertEquals(false,and.getObject(2)); assertNull(and.getObject(3));
        assertEquals(true,or.getObject(0)); assertNull(or.getObject(1)); assertNull(or.getObject(2)); assertEquals(true,or.getObject(3));
        assertEquals(false,a.not().getObject(0)); assertNull(a.not().getObject(2));
    }
}