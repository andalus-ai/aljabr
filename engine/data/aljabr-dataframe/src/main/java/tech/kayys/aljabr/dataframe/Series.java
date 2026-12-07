package tech.kayys.aljabr.dataframe;

import java.util.Objects;

/** Named immutable one-dimensional typed data and entry point for column expressions. */
public final class Series {
    private final String name;
    private final Column values;
    public Series(String name, Column values) { this.name=requireName(name); this.values=Objects.requireNonNull(values); }
    public static Series of(String name,double... values){return new Series(name,DoubleColumn.of(values));}
    public static Series of(String name,long... values){return new Series(name,LongColumn.of(values));}
    public static Series of(String name,boolean... values){return new Series(name,BooleanColumn.of(values));}
    public static Series of(String name,String... values){return new Series(name,StringColumn.of(values));}
    public String name(){return name;} public DataType dataType(){return values.dataType();} public int size(){return values.size();}
    public boolean isNull(int index){return values.isNull(index);} public Object get(int index){return values.getObject(index);}
    public Column values(){return values;} public Series take(int[] indices){return new Series(name,values.take(indices));}

    /** Element-wise arithmetic; integer add/subtract/multiply are overflow checked. */
    public Series add(Series other){return SeriesOps.arithmetic(this,other,SeriesOps.Arithmetic.ADD);}
    public Series subtract(Series other){return SeriesOps.arithmetic(this,other,SeriesOps.Arithmetic.SUBTRACT);}
    public Series multiply(Series other){return SeriesOps.arithmetic(this,other,SeriesOps.Arithmetic.MULTIPLY);}
    /** Division returns FLOAT64 and follows IEEE-754 zero semantics. */
    public Series divide(Series other){return SeriesOps.arithmetic(this,other,SeriesOps.Arithmetic.DIVIDE);}
    public BooleanColumn equalTo(Series other){return SeriesOps.compare(this,other,SeriesOps.Comparison.EQUAL);}
    public BooleanColumn notEqualTo(Series other){return SeriesOps.compare(this,other,SeriesOps.Comparison.NOT_EQUAL);}
    public BooleanColumn greaterThan(Series other){return SeriesOps.compare(this,other,SeriesOps.Comparison.GREATER);}
    public BooleanColumn greaterThanOrEqual(Series other){return SeriesOps.compare(this,other,SeriesOps.Comparison.GREATER_OR_EQUAL);}
    public BooleanColumn lessThan(Series other){return SeriesOps.compare(this,other,SeriesOps.Comparison.LESS);}
    public BooleanColumn lessThanOrEqual(Series other){return SeriesOps.compare(this,other,SeriesOps.Comparison.LESS_OR_EQUAL);}
    /** Number of non-null values, regardless of the Series logical type. */
    public long count() {
        long count = 0;
        for (int i = 0; i < size(); i++) if (!isNull(i)) count++;
        return count;
    }
    /** Number of null entries. */
    public long nullCount() { return size() - count(); }
    /** Descriptive statistics for numeric Series; null entries are excluded. */
    public SeriesStatistics statistics() { return SeriesStatistics.calculate(this); }

    private static String requireName(String value){Objects.requireNonNull(value);if(value.isBlank()||!value.equals(value.trim()))throw new IllegalArgumentException("Series name must be non-blank and have no surrounding whitespace");return value;}
}