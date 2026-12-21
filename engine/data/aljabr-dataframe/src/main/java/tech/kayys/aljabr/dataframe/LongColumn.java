package tech.kayys.aljabr.dataframe;

import java.util.BitSet;
import java.util.Objects;

/** Immutable INT64 column backed by a primitive long array. */
public final class LongColumn implements Column {
    private final long[] values; private final BitSet nulls;
    private LongColumn(long[] values,BitSet nulls){this.values=values.clone();this.nulls=(BitSet)nulls.clone();if(this.nulls.length()>values.length)throw new IllegalArgumentException("Null bitmap exceeds column length");}
    public static LongColumn of(long... values){return new LongColumn(Objects.requireNonNull(values),new BitSet());}
    public static LongColumn nullable(long[] values,BitSet nulls){return new LongColumn(Objects.requireNonNull(values),Objects.requireNonNull(nulls));}
    public static LongColumn from(Long[] values){Objects.requireNonNull(values);long[] raw=new long[values.length];BitSet nulls=new BitSet(values.length);for(int i=0;i<values.length;i++){if(values[i]==null)nulls.set(i);else raw[i]=values[i];}return new LongColumn(raw,nulls);}
    long valueAt(int index) { return values[index]; }
    public long getLong(int index){check(index);if(nulls.get(index))throw new IllegalStateException("Value at index "+index+" is null");return values[index];}
    public long[] toArray(){return values.clone();} public BitSet nullBitmap(){return (BitSet)nulls.clone();}
    public DataType dataType(){return DataType.INT64;} public int size(){return values.length;}
    public boolean isNull(int index){check(index);return nulls.get(index);} public Object getObject(int index){return isNull(index)?null:values[index];}
    public LongColumn take(int[] indices){Objects.requireNonNull(indices);long[] out=new long[indices.length];BitSet missing=new BitSet(indices.length);for(int i=0;i<indices.length;i++){check(indices[i]);out[i]=values[indices[i]];if(nulls.get(indices[i]))missing.set(i);}return new LongColumn(out,missing);}
    private void check(int i){if(i<0||i>=values.length)throw new IndexOutOfBoundsException("index="+i+", size="+values.length);}
}
