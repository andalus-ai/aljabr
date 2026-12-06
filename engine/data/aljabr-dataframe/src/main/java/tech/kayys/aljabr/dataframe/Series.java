package tech.kayys.aljabr.dataframe;

import java.util.Objects;

/** Named immutable one-dimensional typed data. */
public final class Series {
    private final String name; private final Column values;
    public Series(String name,Column values){this.name=requireName(name);this.values=Objects.requireNonNull(values);}
    public static Series of(String name,double... values){return new Series(name,DoubleColumn.of(values));}
    public static Series of(String name,long... values){return new Series(name,LongColumn.of(values));}
    public static Series of(String name,boolean... values){return new Series(name,BooleanColumn.of(values));}
    public static Series of(String name,String... values){return new Series(name,StringColumn.of(values));}
    public String name(){return name;} public DataType dataType(){return values.dataType();} public int size(){return values.size();}
    public boolean isNull(int index){return values.isNull(index);} public Object get(int index){return values.getObject(index);}
    public Column values(){return values;} public Series take(int[] indices){return new Series(name,values.take(indices));}
    private static String requireName(String value){Objects.requireNonNull(value);if(value.isBlank()||!value.equals(value.trim()))throw new IllegalArgumentException("Series name must be non-blank and have no surrounding whitespace");return value;}
}
