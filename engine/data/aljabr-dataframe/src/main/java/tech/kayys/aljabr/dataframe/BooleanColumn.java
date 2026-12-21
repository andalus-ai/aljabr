package tech.kayys.aljabr.dataframe;

import java.util.BitSet;
import java.util.Objects;

/** Immutable bit-packed BOOLEAN column with a separate null bitmap. */
public final class BooleanColumn implements Column {
    private final BitSet values,nulls; private final int size;
    private BooleanColumn(BitSet values,BitSet nulls,int size){this.values=(BitSet)values.clone();this.nulls=(BitSet)nulls.clone();this.size=size;if(this.values.length()>size||this.nulls.length()>size)throw new IllegalArgumentException("Bitmap exceeds column length");}
    public static BooleanColumn of(boolean... values){Objects.requireNonNull(values);BitSet bits=new BitSet(values.length);for(int i=0;i<values.length;i++)if(values[i])bits.set(i);return new BooleanColumn(bits,new BitSet(),values.length);}
    public static BooleanColumn nullable(Boolean[] values){Objects.requireNonNull(values);BitSet bits=new BitSet(values.length),missing=new BitSet(values.length);for(int i=0;i<values.length;i++){if(values[i]==null)missing.set(i);else if(values[i])bits.set(i);}return new BooleanColumn(bits,missing,values.length);}
    static BooleanColumn fromBitmaps(BitSet values, BitSet nulls, int size) {
        Objects.requireNonNull(values, "values");
        Objects.requireNonNull(nulls, "nulls");
        if (size < 0) throw new IllegalArgumentException("size must be >= 0");
        return new BooleanColumn(values, nulls, size);
    }
    BitSet valueBitmap() { return (BitSet) values.clone(); }
    BitSet nullBitmap() { return (BitSet) nulls.clone(); }
    /** Returns matching row positions in ascending order; null entries are excluded. */
    int[] trueIndices() {
        BitSet selected = (BitSet) values.clone();
        selected.andNot(nulls);
        return selected.stream().toArray();
    }
    public boolean getBoolean(int index){check(index);if(nulls.get(index))throw new IllegalStateException("Value at index "+index+" is null");return values.get(index);}
    public DataType dataType(){return DataType.BOOLEAN;} public int size(){return size;}
    public boolean isNull(int index){check(index);return nulls.get(index);} public Object getObject(int index){return isNull(index)?null:values.get(index);}
    public BooleanColumn take(int[] indices){Objects.requireNonNull(indices);BitSet out=new BitSet(indices.length),missing=new BitSet(indices.length);for(int i=0;i<indices.length;i++){check(indices[i]);if(values.get(indices[i]))out.set(i);if(nulls.get(indices[i]))missing.set(i);}return new BooleanColumn(out,missing,indices.length);}
    /** SQL three-valued conjunction; false dominates null. */
    public BooleanColumn and(BooleanColumn other) { return SeriesOps.logical(this, other, true); }
    /** SQL three-valued disjunction; true dominates null. */
    public BooleanColumn or(BooleanColumn other) { return SeriesOps.logical(this, other, false); }
    /** SQL three-valued negation; null remains null. */
    public BooleanColumn not() {
        BitSet inverted = (BitSet) values.clone();
        inverted.flip(0, size);
        inverted.andNot(nulls);
        return new BooleanColumn(inverted, nulls, size);
    }
    private void check(int i){if(i<0||i>=size)throw new IndexOutOfBoundsException("index="+i+", size="+size);}
}
