package tech.kayys.aljabr.dataframe;

import java.util.BitSet;
import java.util.List;

final class ColumnOps {
    private ColumnOps() {}

    static Column takeNullable(Column source, int[] indices) {
        return takeNullable(source, indices, indices.length);
    }

    /**
     * Copies the first {@code size} indexes from a possibly over-allocated selection buffer.
     * The caller owns the buffer and must not mutate it during this operation.
     */
    static Column takeNullable(Column source, int[] indices, int size) {
        checkSelectionSize(indices, size);
        return switch (source.dataType()) {
            case INT64 -> {
                long[] values = new long[size];
                BitSet nulls = new BitSet(size);
                for (int i = 0; i < size; i++) {
                    int index = indices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((LongColumn) source).getLong(index);
                }
                yield LongColumn.nullable(values, nulls);
            }
            case FLOAT64 -> {
                double[] values = new double[size];
                BitSet nulls = new BitSet(size);
                for (int i = 0; i < size; i++) {
                    int index = indices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((DoubleColumn) source).getDouble(index);
                }
                yield DoubleColumn.nullable(values, nulls);
            }
            case DECIMAL -> {
                java.math.BigDecimal[] values = new java.math.BigDecimal[size];
                for (int i = 0; i < size; i++) {
                    int index = indices[i];
                    if (index >= 0 && !source.isNull(index))
                        values[i] = ((DecimalColumn) source).getDecimal(index);
                }
                yield DecimalColumn.nullable(values);
            }
            case BOOLEAN -> {
                BitSet values = new BitSet(size);
                BitSet nulls = new BitSet(size);
                for (int i = 0; i < size; i++) {
                    int index = indices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else if (((BooleanColumn) source).getBoolean(index)) values.set(i);
                }
                yield BooleanColumn.fromBitmaps(values, nulls, size);
            }
            case STRING -> {
                String[] values = new String[size];
                for (int i = 0; i < size; i++) {
                    int index = indices[i];
                    if (index >= 0 && !source.isNull(index)) values[i] = (String) source.getObject(index);
                }
                yield StringColumn.of(values);
            }
        };
    }

    static Column takeCoalesced(Column left, Column right, int[] leftIndices, int[] rightIndices) {
        return takeCoalesced(left, right, leftIndices, rightIndices, leftIndices.length);
    }

    /**
     * Coalesces the first {@code size} pairs from possibly over-allocated join selection buffers.
     * The caller owns both buffers and must not mutate them during this operation.
     */
    static Column takeCoalesced(
            Column left, Column right, int[] leftIndices, int[] rightIndices, int size) {
        checkSelectionSize(leftIndices, size);
        checkSelectionSize(rightIndices, size);
        if (left.dataType() != right.dataType()) throw new IllegalArgumentException("Cannot coalesce different column types");
        return switch (left.dataType()) {
            case INT64 -> {
                long[] values = new long[size];
                BitSet nulls = new BitSet(size);
                for (int i = 0; i < size; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((LongColumn) source).getLong(index);
                }
                yield LongColumn.nullable(values, nulls);
            }
            case DECIMAL -> {
                java.math.BigDecimal[] values = new java.math.BigDecimal[size];
                for (int i = 0; i < size; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index >= 0 && !source.isNull(index))
                        values[i] = ((DecimalColumn) source).getDecimal(index);
                }
                yield DecimalColumn.nullable(values);
            }
            case FLOAT64 -> {
                double[] values = new double[size];
                BitSet nulls = new BitSet(size);
                for (int i = 0; i < size; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((DoubleColumn) source).getDouble(index);
                }
                yield DoubleColumn.nullable(values, nulls);
            }
            case BOOLEAN -> {
                BitSet values = new BitSet(size);
                BitSet nulls = new BitSet(size);
                for (int i = 0; i < size; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else if (((BooleanColumn) source).getBoolean(index)) values.set(i);
                }
                yield BooleanColumn.fromBitmaps(values, nulls, size);
            }
            case STRING -> {
                String[] values = new String[size];
                for (int i = 0; i < size; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index >= 0 && !source.isNull(index)) values[i] = (String) source.getObject(index);
                }
                yield StringColumn.of(values);
            }
        };
    }

    private static void checkSelectionSize(int[] indices, int size) {
        if (size < 0 || size > indices.length) {
            throw new IllegalArgumentException("Selection size must be between 0 and the buffer length");
        }
    }

    static Column replace(Column source, Object target, Object replacement) {
        validateValue(source.dataType(), target, "target");
        validateValue(source.dataType(), replacement, "replacement");
        Object[] values = new Object[source.size()];
        for (int i = 0; i < values.length; i++) {
            Object current = source.getObject(i);
            values[i] = ValueSemantics.equal(current, target) ? replacement : current;
        }
        return fromObjects(source.dataType(), values);
    }

    private static void validateValue(DataType type, Object value, String role) {
        if (value == null) return;
        boolean valid = switch (type) {
            case INT64 -> value instanceof Long;
            case DECIMAL -> value instanceof java.math.BigDecimal;
            case FLOAT64 -> value instanceof Double;
            case BOOLEAN -> value instanceof Boolean;
            case STRING -> value instanceof String;
        };
        if (!valid) throw new IllegalArgumentException(type + " " + role + " must use its exact boxed Java type");
    }

    private static Column fromObjects(DataType type, Object[] values) {
        return switch (type) {
            case DECIMAL -> {
                java.math.BigDecimal[] raw = new java.math.BigDecimal[values.length];
                for (int i = 0; i < values.length; i++) {
                    if (values[i] == null || values[i] instanceof java.math.BigDecimal)
                        raw[i] = (java.math.BigDecimal) values[i];
                    else throw new IllegalArgumentException("DECIMAL replacement must be a BigDecimal");
                }
                yield DecimalColumn.nullable(raw);
            }
            case INT64 -> {
                long[] raw = new long[values.length];
                BitSet nulls = new BitSet(values.length);
                for (int i = 0; i < values.length; i++) {
                    if (values[i] == null) nulls.set(i);
                    else if (values[i] instanceof Long value) raw[i] = value;
                    else throw new IllegalArgumentException("INT64 replacement must be a Long");
                }
                yield LongColumn.nullable(raw, nulls);
            }
            case FLOAT64 -> {
                double[] raw = new double[values.length];
                BitSet nulls = new BitSet(values.length);
                for (int i = 0; i < values.length; i++) {
                    if (values[i] == null) nulls.set(i);
                    else if (values[i] instanceof Double value) raw[i] = value;
                    else throw new IllegalArgumentException("FLOAT64 replacement must be a Double");
                }
                yield DoubleColumn.nullable(raw, nulls);
            }
            case BOOLEAN -> {
                Boolean[] raw = new Boolean[values.length];
                for (int i = 0; i < values.length; i++) {
                    if (values[i] == null || values[i] instanceof Boolean) raw[i] = (Boolean) values[i];
                    else throw new IllegalArgumentException("BOOLEAN replacement must be a Boolean");
                }
                yield BooleanColumn.nullable(raw);
            }
            case STRING -> {
                String[] raw = new String[values.length];
                for (int i = 0; i < values.length; i++) {
                    if (values[i] == null || values[i] instanceof String) raw[i] = (String) values[i];
                    else throw new IllegalArgumentException("STRING replacement must be a String");
                }
                yield StringColumn.of(raw);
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
            case DECIMAL -> {
                java.math.BigDecimal[] values = new java.math.BigDecimal[size];
                int offset = 0;
                for (Series item : series)
                    for (int i = 0; i < item.size(); i++, offset++)
                        if (!item.isNull(i)) values[offset] = (java.math.BigDecimal) item.get(i);
                yield DecimalColumn.nullable(values);
            }
            case BOOLEAN -> {
                BitSet values = new BitSet(size);
                BitSet nulls = new BitSet(size);
                int offset = 0;
                for (Series item : series) {
                    for (int i = 0; i < item.size(); i++, offset++) {
                        if (item.isNull(i)) nulls.set(offset);
                        else if ((Boolean) item.get(i)) values.set(offset);
                    }
                }
                yield BooleanColumn.fromBitmaps(values, nulls, size);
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
