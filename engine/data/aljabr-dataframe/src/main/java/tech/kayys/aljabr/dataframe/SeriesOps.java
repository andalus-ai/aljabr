package tech.kayys.aljabr.dataframe;

import java.util.Objects;

/** Package-level kernels for immutable Series expressions. */
final class SeriesOps {
    private SeriesOps() {}
    enum Arithmetic { ADD, SUBTRACT, MULTIPLY, DIVIDE }
    enum Comparison { EQUAL, NOT_EQUAL, GREATER, GREATER_OR_EQUAL, LESS, LESS_OR_EQUAL }

    static Series arithmetic(Series left, Series right, Arithmetic op) {
        requireCompatible(left, right);
        DataType type = left.dataType();
        if (type != DataType.INT64 && type != DataType.FLOAT64 && type != DataType.DECIMAL)
            throw new IllegalArgumentException("Arithmetic requires INT64, FLOAT64, or DECIMAL series");

        int size = left.size();
        if (type == DataType.INT64) {
            LongColumn a = (LongColumn) left.values();
            LongColumn b = (LongColumn) right.values();
            java.util.BitSet missing = a.nullBitmap();
            missing.or(b.nullBitmap());
            if (op == Arithmetic.DIVIDE) {
                double[] output = new double[size];
                for (int i = 0; i < size; i++) {
                    if (!missing.get(i)) output[i] = (double) a.valueAt(i) / b.valueAt(i);
                }
                return new Series(left.name(), DoubleColumn.nullable(output, missing));
            }
            long[] output = new long[size];
            for (int i = 0; i < size; i++) {
                if (missing.get(i)) continue;
                long x = a.valueAt(i), y = b.valueAt(i);
                output[i] = switch (op) {
                    case ADD -> Math.addExact(x, y);
                    case SUBTRACT -> Math.subtractExact(x, y);
                    case MULTIPLY -> Math.multiplyExact(x, y);
                    case DIVIDE -> throw new AssertionError();
                };
            }
            return new Series(left.name(), LongColumn.nullable(output, missing));
        }

        if (type == DataType.FLOAT64) {
            DoubleColumn a = (DoubleColumn) left.values();
            DoubleColumn b = (DoubleColumn) right.values();
            java.util.BitSet missing = a.nullBitmap();
            missing.or(b.nullBitmap());
            double[] output = new double[size];
            for (int i = 0; i < size; i++) {
                if (missing.get(i)) continue;
                double x = a.valueAt(i), y = b.valueAt(i);
                output[i] = switch (op) {
                    case ADD -> x + y;
                    case SUBTRACT -> x - y;
                    case MULTIPLY -> x * y;
                    case DIVIDE -> x / y;
                };
            }
            return new Series(left.name(), DoubleColumn.nullable(output, missing));
        }

        DecimalColumn a = (DecimalColumn) left.values();
        DecimalColumn b = (DecimalColumn) right.values();
        if (op == Arithmetic.DIVIDE) {
            double[] output = new double[size];
            java.util.BitSet missing = new java.util.BitSet(size);
            for (int i = 0; i < size; i++) {
                java.math.BigDecimal x = a.valueAt(i), y = b.valueAt(i);
                if (x == null || y == null) {
                    missing.set(i);
                    continue;
                }
                output[i] = x.doubleValue() / y.doubleValue();
            }
            return new Series(left.name(), DoubleColumn.nullable(output, missing));
        }
        java.math.BigDecimal[] output = new java.math.BigDecimal[size];
        for (int i = 0; i < size; i++) {
            java.math.BigDecimal x = a.valueAt(i), y = b.valueAt(i);
            if (x == null || y == null) continue;
            output[i] = switch (op) {
                case ADD -> x.add(y);
                case SUBTRACT -> x.subtract(y);
                case MULTIPLY -> x.multiply(y);
                case DIVIDE -> throw new AssertionError();
            };
        }
        return new Series(left.name(), DecimalColumn.nullable(output));
    }

    static BooleanColumn compare(Series left, Series right, Comparison op) {
        requireCompatible(left, right);
        DataType type = left.dataType();
        if (type == DataType.BOOLEAN && op != Comparison.EQUAL && op != Comparison.NOT_EQUAL)
            throw new IllegalArgumentException("Ordering BOOLEAN values is not supported");

        int size = left.size();
        java.util.BitSet values = new java.util.BitSet(size);
        java.util.BitSet nulls = new java.util.BitSet(size);
        if (type == DataType.INT64) {
            LongColumn a = (LongColumn) left.values(), b = (LongColumn) right.values();
            java.util.BitSet missing = a.nullBitmap();
            missing.or(b.nullBitmap());
            nulls.or(missing);
            for (int i = 0; i < size; i++) {
                if (!missing.get(i) && matches(Long.compare(a.valueAt(i), b.valueAt(i)), op))
                    values.set(i);
            }
        } else if (type == DataType.FLOAT64) {
            DoubleColumn a = (DoubleColumn) left.values(), b = (DoubleColumn) right.values();
            java.util.BitSet missing = a.nullBitmap();
            missing.or(b.nullBitmap());
            nulls.or(missing);
            for (int i = 0; i < size; i++) {
                if (!missing.get(i) && matches(Double.compare(a.valueAt(i), b.valueAt(i)), op))
                    values.set(i);
            }
        } else if (type == DataType.DECIMAL) {
            DecimalColumn a = (DecimalColumn) left.values(), b = (DecimalColumn) right.values();
            for (int i = 0; i < size; i++) {
                java.math.BigDecimal x = a.valueAt(i), y = b.valueAt(i);
                if (x == null || y == null) nulls.set(i);
                else if (matches(x.compareTo(y), op)) values.set(i);
            }
        } else {
            for (int i = 0; i < size; i++) {
                if (left.isNull(i) || right.isNull(i)) {
                    nulls.set(i);
                    continue;
                }
                if (matches(compareValues(left.get(i), right.get(i), type), op)) values.set(i);
            }
        }
        return BooleanColumn.fromBitmaps(values, nulls, size);
    }

    private static boolean matches(int comparison, Comparison op) {
        return switch (op) {
            case EQUAL -> comparison == 0;
            case NOT_EQUAL -> comparison != 0;
            case GREATER -> comparison > 0;
            case GREATER_OR_EQUAL -> comparison >= 0;
            case LESS -> comparison < 0;
            case LESS_OR_EQUAL -> comparison <= 0;
        };
    }

    static BooleanColumn logical(BooleanColumn left, BooleanColumn right, boolean and) {
        Objects.requireNonNull(left); Objects.requireNonNull(right);
        if(left.size()!=right.size()) throw new IllegalArgumentException("Series length mismatch");
        java.util.BitSet leftNulls = left.nullBitmap();
        java.util.BitSet rightNulls = right.nullBitmap();
        java.util.BitSet leftValues = left.valueBitmap();
        java.util.BitSet rightValues = right.valueBitmap();
        java.util.BitSet values;
        java.util.BitSet nulls;
        if (and) {
            values = (java.util.BitSet) leftValues.clone();
            values.and(rightValues);
            java.util.BitSet falseValues = (java.util.BitSet) leftValues.clone();
            falseValues.flip(0, left.size());
            falseValues.andNot(leftNulls);
            java.util.BitSet rightFalse = (java.util.BitSet) rightValues.clone();
            rightFalse.flip(0, right.size());
            rightFalse.andNot(rightNulls);
            falseValues.or(rightFalse);
            nulls = (java.util.BitSet) leftNulls.clone();
            nulls.or(rightNulls);
            nulls.andNot(falseValues);
        } else {
            values = (java.util.BitSet) leftValues.clone();
            values.or(rightValues);
            nulls = (java.util.BitSet) leftNulls.clone();
            nulls.or(rightNulls);
            nulls.andNot(values);
        }
        return BooleanColumn.fromBitmaps(values, nulls, left.size());
    }

    private static void requireCompatible(Series left,Series right) {
        Objects.requireNonNull(left,"left"); Objects.requireNonNull(right,"right");
        if(left.size()!=right.size()) throw new IllegalArgumentException("Series length mismatch");
        if(left.dataType()!=right.dataType()) throw new IllegalArgumentException("Series type mismatch: "+left.dataType()+" and "+right.dataType());
    }
    @SuppressWarnings("unchecked")
    private static int compareValues(Object a,Object b,DataType type) {
        return switch(type) {
            case INT64 -> Long.compare((Long)a,(Long)b);
            case FLOAT64 -> Double.compare((Double)a,(Double)b);
            case DECIMAL -> ((java.math.BigDecimal)a).compareTo((java.math.BigDecimal)b);
            case BOOLEAN -> Boolean.compare((Boolean)a,(Boolean)b);
            case STRING -> ((String)a).compareTo((String)b);
        };
    }
}