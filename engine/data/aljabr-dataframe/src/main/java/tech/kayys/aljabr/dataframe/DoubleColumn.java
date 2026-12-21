package tech.kayys.aljabr.dataframe;

import java.util.BitSet;
import java.util.Objects;

/** Immutable FLOAT64 column backed by a primitive double array. */
public final class DoubleColumn implements Column {
    private final double[] values;
    private final BitSet nulls;
    private DoubleColumn(double[] values, BitSet nulls) {
        this.values = values.clone(); this.nulls = (BitSet) nulls.clone();
        if (this.nulls.length() > values.length) throw new IllegalArgumentException("Null bitmap exceeds column length");
    }
    public static DoubleColumn of(double... values) { return new DoubleColumn(Objects.requireNonNull(values), new BitSet()); }
    public static DoubleColumn nullable(double[] values, BitSet nulls) { return new DoubleColumn(Objects.requireNonNull(values), Objects.requireNonNull(nulls)); }
    public static DoubleColumn from(Double[] values) {
        Objects.requireNonNull(values); double[] raw = new double[values.length]; BitSet nulls = new BitSet(values.length);
        for (int i=0;i<values.length;i++) { if (values[i]==null) nulls.set(i); else raw[i]=values[i]; }
        return new DoubleColumn(raw,nulls);
    }
    double valueAt(int index) { return values[index]; }
    public double getDouble(int index) { check(index); if(nulls.get(index)) throw new IllegalStateException("Value at index "+index+" is null"); return values[index]; }
    public double[] toArray() { return values.clone(); }
    public BitSet nullBitmap() { return (BitSet)nulls.clone(); }
    public DataType dataType() { return DataType.FLOAT64; }
    public int size() { return values.length; }
    public boolean isNull(int index) { check(index); return nulls.get(index); }
    public Object getObject(int index) { return isNull(index) ? null : values[index]; }
    public DoubleColumn take(int[] indices) {
        Objects.requireNonNull(indices); double[] out=new double[indices.length]; BitSet missing=new BitSet(indices.length);
        for(int i=0;i<indices.length;i++){check(indices[i]);out[i]=values[indices[i]];if(nulls.get(indices[i]))missing.set(i);}
        return new DoubleColumn(out,missing);
    }
    private void check(int i){if(i<0||i>=values.length)throw new IndexOutOfBoundsException("index="+i+", size="+values.length);}
}
