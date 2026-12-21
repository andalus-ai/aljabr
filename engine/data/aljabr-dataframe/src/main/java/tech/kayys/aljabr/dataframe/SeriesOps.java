package tech.kayys.aljabr.dataframe;

import java.util.Objects;

/** Package-level kernels for immutable Series expressions. */
final class SeriesOps {
    private SeriesOps() {}
    enum Arithmetic { ADD, SUBTRACT, MULTIPLY, DIVIDE }
    enum Comparison { EQUAL, NOT_EQUAL, GREATER, GREATER_OR_EQUAL, LESS, LESS_OR_EQUAL }

    static Series arithmetic(Series left, Series right, Arithmetic op) {
        requireCompatible(left, right);
        if (left.dataType() != DataType.INT64 && left.dataType() != DataType.FLOAT64
                && left.dataType() != DataType.DECIMAL)
            throw new IllegalArgumentException("Arithmetic requires INT64, FLOAT64, or DECIMAL series");
        if (op == Arithmetic.DIVIDE) {
            double[] out = new double[left.size()]; java.util.BitSet nulls = new java.util.BitSet(out.length);
            for (int i=0;i<out.length;i++) {
                if (left.isNull(i)||right.isNull(i)) { nulls.set(i); continue; }
                out[i] = ((Number)left.get(i)).doubleValue()/((Number)right.get(i)).doubleValue();
            }
            return new Series(left.name(), DoubleColumn.nullable(out,nulls));
        }
        if (left.dataType()==DataType.DECIMAL) {
            java.math.BigDecimal[] out = new java.math.BigDecimal[left.size()];
            java.util.BitSet nulls = new java.util.BitSet(out.length);
            for (int i = 0; i < out.length; i++) {
                if (left.isNull(i) || right.isNull(i)) { nulls.set(i); continue; }
                java.math.BigDecimal a = (java.math.BigDecimal) left.get(i);
                java.math.BigDecimal b = (java.math.BigDecimal) right.get(i);
                out[i] = switch (op) {
                    case ADD -> a.add(b);
                    case SUBTRACT -> a.subtract(b);
                    case MULTIPLY -> a.multiply(b);
                    case DIVIDE -> throw new AssertionError();
                };
            }
            return new Series(left.name(), DecimalColumn.nullable(out));
        }
        if (left.dataType()==DataType.INT64) {
            long[] out=new long[left.size()]; java.util.BitSet nulls=new java.util.BitSet(out.length);
            for(int i=0;i<out.length;i++) {
                if(left.isNull(i)||right.isNull(i)){nulls.set(i);continue;}
                long a=(Long)left.get(i), b=(Long)right.get(i);
                out[i]=switch(op){case ADD->Math.addExact(a,b);case SUBTRACT->Math.subtractExact(a,b);case MULTIPLY->Math.multiplyExact(a,b);case DIVIDE->throw new AssertionError();};
            }
            return new Series(left.name(),LongColumn.nullable(out,nulls));
        }
        double[] out=new double[left.size()]; java.util.BitSet nulls=new java.util.BitSet(out.length);
        for(int i=0;i<out.length;i++) {
            if(left.isNull(i)||right.isNull(i)){nulls.set(i);continue;}
            double a=(Double)left.get(i), b=(Double)right.get(i);
            out[i]=switch(op){case ADD->a+b;case SUBTRACT->a-b;case MULTIPLY->a*b;case DIVIDE->throw new AssertionError();};
        }
        return new Series(left.name(),DoubleColumn.nullable(out,nulls));
    }

    static BooleanColumn compare(Series left, Series right, Comparison op) {
        requireCompatible(left,right);
        if(left.dataType()==DataType.BOOLEAN && op!=Comparison.EQUAL && op!=Comparison.NOT_EQUAL)
            throw new IllegalArgumentException("Ordering BOOLEAN values is not supported");
        Boolean[] out=new Boolean[left.size()];
        for(int i=0;i<out.length;i++) {
            if(left.isNull(i)||right.isNull(i)) continue;
            int c=compareValues(left.get(i),right.get(i),left.dataType());
            out[i]=switch(op){case EQUAL->c==0;case NOT_EQUAL->c!=0;case GREATER->c>0;case GREATER_OR_EQUAL->c>=0;case LESS->c<0;case LESS_OR_EQUAL->c<=0;};
        }
        return BooleanColumn.nullable(out);
    }

    static BooleanColumn logical(BooleanColumn left, BooleanColumn right, boolean and) {
        Objects.requireNonNull(left); Objects.requireNonNull(right);
        if(left.size()!=right.size()) throw new IllegalArgumentException("Series length mismatch");
        Boolean[] out=new Boolean[left.size()];
        for(int i=0;i<out.length;i++) {
            Boolean a=(Boolean)left.getObject(i), b=(Boolean)right.getObject(i);
            if(and) {
                if(Boolean.FALSE.equals(a)||Boolean.FALSE.equals(b)) out[i]=false;
                else if(a!=null&&b!=null) out[i]=true;
            } else {
                if(Boolean.TRUE.equals(a)||Boolean.TRUE.equals(b)) out[i]=true;
                else if(a!=null&&b!=null) out[i]=false;
            }
        }
        return BooleanColumn.nullable(out);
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