package tech.kayys.aljabr.dataframe;

import java.math.BigDecimal;
import java.util.Objects;

/** Immutable nullable DECIMAL column backed by a copied BigDecimal reference array. */
public final class DecimalColumn implements Column {
    private final BigDecimal[] values;
    private DecimalColumn(BigDecimal[] values) {
        this.values = values.clone();
    }
    public static DecimalColumn of(BigDecimal... values) {
        Objects.requireNonNull(values, "values");
        for (BigDecimal value : values)
            Objects.requireNonNull(value, "DECIMAL values cannot be null; use nullable");
        return new DecimalColumn(values);
    }
    public static DecimalColumn nullable(BigDecimal[] values) {
        Objects.requireNonNull(values, "values");
        return new DecimalColumn(values);
    }
    BigDecimal valueAt(int index) { return values[index]; }
    public BigDecimal getDecimal(int index) {
        BigDecimal value = values[check(index)];
        if (value == null) throw new IllegalStateException("Value at index " + index + " is null");
        return value;
    }
    public BigDecimal[] toArray() { return values.clone(); }
    @Override public DataType dataType() { return DataType.DECIMAL; }
    @Override public int size() { return values.length; }
    @Override public boolean isNull(int index) { return values[check(index)] == null; }
    @Override public Object getObject(int index) { return values[check(index)]; }
    @Override public DecimalColumn take(int[] indices) {
        Objects.requireNonNull(indices, "indices");
        BigDecimal[] output = new BigDecimal[indices.length];
        for (int i = 0; i < indices.length; i++) output[i] = values[check(indices[i])];
        return new DecimalColumn(output);
    }
    private int check(int index) {
        if (index < 0 || index >= values.length)
            throw new IndexOutOfBoundsException("index=" + index + ", size=" + values.length);
        return index;
    }
}
