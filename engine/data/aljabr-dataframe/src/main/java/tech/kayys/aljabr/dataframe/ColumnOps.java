package tech.kayys.aljabr.dataframe;

import java.util.BitSet;
import java.util.List;

final class ColumnOps {
    private ColumnOps() {}

    static Column takeNullable(Column source, int[] indices) {
        return switch (source.dataType()) {
            case INT64 -> {
                long[] values = new long[indices.length];
                BitSet nulls = new BitSet(indices.length);
                for (int i = 0; i < indices.length; i++) {
                    int index = indices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((Number) source.getObject(index)).longValue();
                }
                yield LongColumn.nullable(values, nulls);
            }
            case FLOAT64 -> {
                double[] values = new double[indices.length];
                BitSet nulls = new BitSet(indices.length);
                for (int i = 0; i < indices.length; i++) {
                    int index = indices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((Number) source.getObject(index)).doubleValue();
                }
                yield DoubleColumn.nullable(values, nulls);
            }
            case BOOLEAN -> {
                Boolean[] values = new Boolean[indices.length];
                for (int i = 0; i < indices.length; i++) {
                    int index = indices[i];
                    if (index >= 0 && !source.isNull(index)) values[i] = (Boolean) source.getObject(index);
                }
                yield BooleanColumn.nullable(values);
            }
            case STRING -> {
                String[] values = new String[indices.length];
                for (int i = 0; i < indices.length; i++) {
                    int index = indices[i];
                    if (index >= 0 && !source.isNull(index)) values[i] = (String) source.getObject(index);
                }
                yield StringColumn.of(values);
            }
        };
    }

    static Column takeCoalesced(Column left, Column right, int[] leftIndices, int[] rightIndices) {
        if (left.dataType() != right.dataType()) throw new IllegalArgumentException("Cannot coalesce different column types");
        return switch (left.dataType()) {
            case INT64 -> {
                long[] values = new long[leftIndices.length];
                BitSet nulls = new BitSet(leftIndices.length);
                for (int i = 0; i < leftIndices.length; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((Number) source.getObject(index)).longValue();
                }
                yield LongColumn.nullable(values, nulls);
            }
            case FLOAT64 -> {
                double[] values = new double[leftIndices.length];
                BitSet nulls = new BitSet(leftIndices.length);
                for (int i = 0; i < leftIndices.length; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((Number) source.getObject(index)).doubleValue();
                }
                yield DoubleColumn.nullable(values, nulls);
            }
            case BOOLEAN -> {
                Boolean[] values = new Boolean[leftIndices.length];
                for (int i = 0; i < leftIndices.length; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index >= 0 && !source.isNull(index)) values[i] = (Boolean) source.getObject(index);
                }
                yield BooleanColumn.nullable(values);
            }
            case STRING -> {
                String[] values = new String[leftIndices.length];
                for (int i = 0; i < leftIndices.length; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index >= 0 && !source.isNull(index)) values[i] = (String) source.getObject(index);
                }
                yield StringColumn.of(values);
            }
        };
    }

    static Column concat(List<Series> series) {
        int size = 0;
        DataType type = series.get(0).dataType();
        for (Series item : series) {
            if (item.dataType() != type) throw new IllegalArgumentException("Column type mismatch for " + item.name());
            size = Math.addExact(size, item.size());
        }
        int[] indices = new int[size];
        java.util.Arrays.fill(indices, -1);
        return switch (type) {
            case INT64 -> {
                long[] values = new long[size];
                BitSet nulls = new BitSet(size);
                int offset = 0;
                for (Series item : series) {
                    for (int i = 0; i < item.size(); i++, offset++) {
                        if (item.isNull(i)) nulls.set(offset);
                        else values[offset] = ((Number) item.get(i)).longValue();
                    }
                }
                yield LongColumn.nullable(values, nulls);
            }
            case FLOAT64 -> {
                double[] values = new double[size];
                BitSet nulls = new BitSet(size);
                int offset = 0;
                for (Series item : series) {
                    for (int i = 0; i < item.size(); i++, offset++) {
                        if (item.isNull(i)) nulls.set(offset);
                        else values[offset] = ((Number) item.get(i)).doubleValue();
                    }
                }
                yield DoubleColumn.nullable(values, nulls);
            }
            case BOOLEAN -> {
                Boolean[] values = new Boolean[size];
                int offset = 0;
                for (Series item : series)
                    for (int i = 0; i < item.size(); i++, offset++)
                        if (!item.isNull(i)) values[offset] = (Boolean) item.get(i);
                yield BooleanColumn.nullable(values);
            }
            case STRING -> {
                String[] values = new String[size];
                int offset = 0;
                for (Series item : series)
                    for (int i = 0; i < item.size(); i++, offset++)
                        if (!item.isNull(i)) values[offset] = (String) item.get(i);
                yield StringColumn.of(values);
            }
        };
    }
}
