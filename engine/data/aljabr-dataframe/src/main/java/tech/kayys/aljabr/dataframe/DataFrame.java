package tech.kayys.aljabr.dataframe;

import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Predicate;

/** Immutable eager in-memory columnar table with deterministic column order. */
public final class DataFrame {
    private final Map<String,Series> columns; private final int rowCount;
    private DataFrame(Map<String,Series> columns,int rowCount){this.columns=Collections.unmodifiableMap(new LinkedHashMap<>(columns));this.rowCount=rowCount;}
    public static DataFrame of(Series... series){
        Objects.requireNonNull(series);LinkedHashMap<String,Series> map=new LinkedHashMap<>();int rows=series.length==0?0:Objects.requireNonNull(series[0]).size();
        for(int i=0;i<series.length;i++){Series item=Objects.requireNonNull(series[i],"series["+i+"]");if(item.size()!=rows)throw new IllegalArgumentException("Column '"+item.name()+"' has "+item.size()+" rows; expected "+rows);if(map.putIfAbsent(item.name(),item)!=null)throw new IllegalArgumentException("Duplicate column name: "+item.name());}
        return new DataFrame(map,rows);
    }
    public static DataFrame empty(){return new DataFrame(Map.of(),0);}
    public int rowCount(){return rowCount;} public int columnCount(){return columns.size();}
    public List<String> columnNames(){return List.copyOf(columns.keySet());} public List<Series> columns(){return List.copyOf(columns.values());}
    public boolean hasColumn(String name){return columns.containsKey(name);}
    public Series column(String name){Series value=columns.get(Objects.requireNonNull(name));if(value==null)throw new IllegalArgumentException("Unknown column: "+name);return value;}
    public Row row(int index){checkRow(index);return new Row(this,index);}
    /** Groups rows by one or more columns, preserving first-seen group order. */
    public GroupedDataFrame groupBy(String... keyColumns) {
        Objects.requireNonNull(keyColumns, "keyColumns");
        if (keyColumns.length == 0) throw new IllegalArgumentException("At least one group key is required");
        String[] keys = keyColumns.clone();
        java.util.LinkedHashSet<String> unique = new java.util.LinkedHashSet<>();
        for (String key : keys) {
            column(key);
            if (!unique.add(key)) throw new IllegalArgumentException("Duplicate group key: " + key);
        }
        return new GroupedDataFrame(this, keys);
    }
    public DataFrame select(String... names){Objects.requireNonNull(names);LinkedHashMap<String,Series> selected=new LinkedHashMap<>();for(String name:names){Series value=column(name);if(selected.putIfAbsent(name,value)!=null)throw new IllegalArgumentException("Duplicate selected column: "+name);}return new DataFrame(selected,rowCount);}
    public DataFrame withColumn(Series series){Objects.requireNonNull(series);if(series.size()!=rowCount)throw new IllegalArgumentException("Column '"+series.name()+"' has "+series.size()+" rows; expected "+rowCount);LinkedHashMap<String,Series> copy=new LinkedHashMap<>(columns);copy.put(series.name(),series);return new DataFrame(copy,rowCount);}
    public DataFrame drop(String... names){Objects.requireNonNull(names);LinkedHashMap<String,Series> copy=new LinkedHashMap<>(columns);for(String name:names)if(copy.remove(Objects.requireNonNull(name))==null)throw new IllegalArgumentException("Unknown column: "+name);return new DataFrame(copy,rowCount);}
    /** Null mask entries are treated as false. */
    public DataFrame filter(BooleanColumn mask){Objects.requireNonNull(mask);if(mask.size()!=rowCount)throw new IllegalArgumentException("Mask length mismatch");int count=0;for(int i=0;i<rowCount;i++)if(!mask.isNull(i)&&mask.getBoolean(i))count++;int[] indices=new int[count];for(int i=0,p=0;i<rowCount;i++)if(!mask.isNull(i)&&mask.getBoolean(i))indices[p++]=i;return take(indices);}
    public DataFrame filter(Predicate<Row> predicate){Objects.requireNonNull(predicate);int[] indices=new int[rowCount];int count=0;for(int i=0;i<rowCount;i++)if(predicate.test(new Row(this,i)))indices[count++]=i;return take(Arrays.copyOf(indices,count));}
    public DataFrame head(int count){if(count<0)throw new IllegalArgumentException("count must be >= 0");return slice(0,Math.min(count,rowCount));}
    public DataFrame tail(int count){if(count<0)throw new IllegalArgumentException("count must be >= 0");return slice(Math.max(0,rowCount-count),rowCount);}
    public DataFrame slice(int from,int to){if(from<0||to<from||to>rowCount)throw new IndexOutOfBoundsException("Invalid slice ["+from+", "+to+") for "+rowCount+" rows");int[] indices=new int[to-from];for(int i=0;i<indices.length;i++)indices[i]=from+i;return take(indices);}
    /** Stable sort; null values remain last in ascending and descending order. */
    public DataFrame sortBy(String name,boolean ascending){Series key=column(name);Integer[] order=new Integer[rowCount];for(int i=0;i<rowCount;i++)order[i]=i;Arrays.sort(order,(a,b)->{Object x=key.get(a),y=key.get(b);if(x==null)return y==null?0:1;if(y==null)return -1;int c=compare(x,y);return ascending?c:-c;});int[] indices=new int[rowCount];for(int i=0;i<rowCount;i++)indices[i]=order[i];return take(indices);}
    private DataFrame take(int[] indices){LinkedHashMap<String,Series> selected=new LinkedHashMap<>();columns.forEach((name,series)->selected.put(name,series.take(indices)));return new DataFrame(selected,indices.length);}
    @SuppressWarnings({"rawtypes","unchecked"}) private static int compare(Object a,Object b){if(a instanceof Long x&&b instanceof Long y)return Long.compare(x,y);if(a instanceof Double x&&b instanceof Double y)return Double.compare(x,y);if(a instanceof Number x&&b instanceof Number y)return Double.compare(x.doubleValue(),y.doubleValue());if(a.getClass().isInstance(b)&&a instanceof Comparable c)return c.compareTo(b);throw new IllegalArgumentException("Values are not mutually comparable: "+a.getClass()+" and "+b.getClass());}
    private void checkRow(int index){if(index<0||index>=rowCount)throw new IndexOutOfBoundsException("row="+index+", size="+rowCount);}
    @Override public String toString(){return "DataFrame[rows="+rowCount+", columns="+columnNames()+"]";}
}
