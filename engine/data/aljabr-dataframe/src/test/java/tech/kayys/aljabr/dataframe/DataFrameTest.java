package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;
import java.util.BitSet;
import org.junit.jupiter.api.Test;

class DataFrameTest {
 @Test void buildsTypedFrame(){DataFrame f=DataFrame.of(Series.of("id",1L,2L,3L),Series.of("score",1.5,2.5,3.5),Series.of("name","Ada","Linus","Grace"));assertEquals(3,f.rowCount());assertEquals(DataType.INT64,f.column("id").dataType());assertEquals("Linus",f.row(1).get("name"));assertEquals(2.5,(double)f.column("score").get(1),0.0);}
 @Test void filtersSortsAndSlicesWithoutMutation(){DataFrame f=DataFrame.of(Series.of("id",1L,2L,3L,4L),Series.of("score",3.0,1.0,4.0,2.0));DataFrame even=f.filter(row->(long)row.get("id")%2==0);DataFrame sorted=f.sortBy("score",true);assertEquals(2,even.rowCount());assertEquals(2L,even.row(0).get("id"));assertEquals(2L,sorted.row(0).get("id"));assertEquals(4,f.rowCount());assertEquals(2,f.tail(2).rowCount());}
 @Test void primitiveNullsAreExplicit(){BitSet nulls=new BitSet();nulls.set(1);DoubleColumn c=DoubleColumn.nullable(new double[]{1,0,3},nulls);DataFrame f=DataFrame.of(new Series("value",c));assertTrue(f.column("value").isNull(1));assertNull(f.column("value").get(1));assertThrows(IllegalStateException.class,()->c.getDouble(1));assertEquals(3,c.getDouble(2),0.0);}
 @Test void nullMaskEntriesAreFalse(){DataFrame f=DataFrame.of(Series.of("id",1L,2L,3L));DataFrame selected=f.filter(BooleanColumn.nullable(new Boolean[]{true,null,false}));assertEquals(1,selected.rowCount());assertEquals(1L,selected.row(0).get("id"));}
 @Test void predicateFilterEvaluatesOnceAndPreservesOrder(){DataFrame f=DataFrame.of(Series.of("id",0L,1L,2L,3L,4L,5L));java.util.concurrent.atomic.AtomicInteger calls=new java.util.concurrent.atomic.AtomicInteger();DataFrame selected=f.filter(row->{calls.incrementAndGet();return ((long)row.get("id")&1L)==1L;});assertEquals(6,calls.get());assertEquals(3,selected.rowCount());assertEquals(1L,selected.row(0).get("id"));assertEquals(3L,selected.row(1).get("id"));assertEquals(5L,selected.row(2).get("id"));assertEquals(0,f.filter(row->false).rowCount());}
 @Test void dropNullsPreservesRowsAndHandlesEmptySubset(){DataFrame f=DataFrame.of(new Series("a",LongColumn.from(new Long[]{1L,null,3L,4L})),Series.of("b","x","y","z","w"));DataFrame selected=f.dropNulls("a");assertEquals(3,selected.rowCount());assertEquals(1L,selected.row(0).get("a"));assertEquals(4L,selected.row(2).get("a"));assertEquals(4,f.dropNulls(new String[0]).rowCount());}
 @Test void rejectsMismatchedAndDuplicateColumns(){assertThrows(IllegalArgumentException.class,()->DataFrame.of(Series.of("a",1L,2L),Series.of("b",1L)));assertThrows(IllegalArgumentException.class,()->DataFrame.of(Series.of("a",1L),Series.of("a",2L)));}
 @Test void int64SortPreservesValuesBeyondDoublePrecision(){long low=9_007_199_254_740_992L;long high=low+1;DataFrame f=DataFrame.of(Series.of("id",high,low));DataFrame sorted=f.sortBy("id",true);assertEquals(low,sorted.row(0).get("id"));assertEquals(high,sorted.row(1).get("id"));}
 @Test void ownsInputArrays(){double[] source={1,2};DoubleColumn c=DoubleColumn.of(source);source[0]=99;assertEquals(1,c.getDouble(0),0.0);assertFalse(c.nullBitmap().get(0));}
}
