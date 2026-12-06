package tech.kayys.aljabr.dataframe;

import java.util.Objects;

/** Immutable STRING column backed by a copied reference array. */
public final class StringColumn implements Column {
    private final String[] values;
    private StringColumn(String[] values){this.values=values.clone();}
    public static StringColumn of(String... values){return new StringColumn(Objects.requireNonNull(values));}
    public String getString(int index){return values[check(index)];} public String[] toArray(){return values.clone();}
    public DataType dataType(){return DataType.STRING;} public int size(){return values.length;}
    public boolean isNull(int index){return values[check(index)]==null;} public Object getObject(int index){return values[check(index)];}
    public StringColumn take(int[] indices){Objects.requireNonNull(indices);String[] out=new String[indices.length];for(int i=0;i<indices.length;i++)out[i]=values[check(indices[i])];return new StringColumn(out);}
    private int check(int i){if(i<0||i>=values.length)throw new IndexOutOfBoundsException("index="+i+", size="+values.length);return i;}
}
