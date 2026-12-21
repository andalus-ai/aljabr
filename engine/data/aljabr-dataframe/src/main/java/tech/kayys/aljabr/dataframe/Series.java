package tech.kayys.aljabr.dataframe;

import java.util.Objects;

/** Named immutable one-dimensional typed data and entry point for column expressions. */
public final class Series {
    private final String name;
    private final Column values;
    public Series(String name, Column values) { this.name=requireName(name); this.values=Objects.requireNonNull(values); }
    public static Series of(String name,double... values){return new Series(name,DoubleColumn.of(values));}
    public static Series of(String name,long... values){return new Series(name,LongColumn.of(values));}
    public static Series of(String name,java.math.BigDecimal... values){return new Series(name,DecimalColumn.nullable(values));}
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
    /** Population standard deviation; empty when this Series has no numeric values. */
    public java.util.OptionalDouble populationStandardDeviation() {
        return statistics().populationStandardDeviation();
    }
    /** Sample standard deviation; empty when fewer than two numeric values are present. */
    public java.util.OptionalDouble sampleStandardDeviation() {
        return statistics().sampleStandardDeviation();
    }
    /**
     * Returns the linearly interpolated quantile using the conventional
     * position p * (n - 1). Null values are excluded. Exact INT64 observations
     * are returned as Long; interpolated INT64 values are returned as BigDecimal
     * to preserve integer precision, while interpolated FLOAT64 values are
     * returned as Double.
     *
     * <p>FLOAT64 values use {@link Double#compare(double, double)} ordering,
     * which places NaN after positive infinity. An empty/all-null Series
     * returns an empty Optional.</p>
     *
     * @param probability quantile probability in the inclusive range [0, 1]
     * @throws IllegalArgumentException if probability is NaN, infinite, or outside [0, 1]
     */
    public java.util.Optional<Number> quantile(double probability) {
        return SeriesQuantiles.quantile(this, probability);
    }

    /**
     * Computes multiple quantiles in the supplied order. The underlying values
     * are sorted once, so requesting several probabilities avoids repeated sorts.
     * Duplicate probabilities are retained; an empty input returns an empty list.
     */
    public java.util.List<java.util.Optional<Number>> quantiles(double... probabilities) {
        return SeriesQuantiles.quantiles(this, probabilities);
    }

    /** Median, equivalent to {@code quantile(0.5)}. */
    public java.util.Optional<Number> median() {
        return quantile(0.5);
    }

    private static String requireName(String value){Objects.requireNonNull(value);if(value.isBlank()||!value.equals(value.trim()))throw new IllegalArgumentException("Series name must be non-blank and have no surrounding whitespace");return value;}
}