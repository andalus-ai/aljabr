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

    /**
     * Summarizes all numeric columns (INT64, FLOAT64, and DECIMAL), preserving source
     * column order and exact integer statistics.
     */
    public DataFrameStatistics describe() {
        return describe(new String[0]);
    }

    /**
     * Summarizes the selected numeric columns in the supplied order. With no
     * names, all numeric columns are included and non-numeric columns skipped.
     *
     * @throws IllegalArgumentException if a selected column is unknown,
     *         non-numeric, or repeated
     */
    public DataFrameStatistics describe(String... columnNames) {
        Objects.requireNonNull(columnNames, "columnNames");
        LinkedHashMap<String, SeriesStatistics> summaries = new LinkedHashMap<>();
        if (columnNames.length == 0) {
            for (Series series : columns.values()) {
                if (series.dataType() == DataType.INT64 || series.dataType() == DataType.FLOAT64 || series.dataType() == DataType.DECIMAL)
                    summaries.put(series.name(), series.statistics());
            }
        } else {
            for (String name : columnNames) {
                Series series = column(name);
                if (series.dataType() != DataType.INT64 && series.dataType() != DataType.FLOAT64 && series.dataType() != DataType.DECIMAL)
                    throw new IllegalArgumentException("Descriptive statistics require a numeric column: " + name);
                if (summaries.putIfAbsent(name, series.statistics()) != null)
                    throw new IllegalArgumentException("Duplicate describe column: " + name);
            }
        }
        return new DataFrameStatistics(summaries);
    }
    /**
     * Computes quantiles for every numeric column (INT64, FLOAT64, and DECIMAL), preserving source column order.
     * Non-numeric columns are skipped. At least one probability is required.
     */
    public DataFramePercentiles percentiles(double... probabilities) {
        return computePercentiles(null, probabilities);
    }

    /**
     * Computes quantiles for selected numeric columns in the supplied order.
     * An empty selection includes all numeric columns and skips non-numeric columns.
     * Each probability follows Series.quantile(double).
     */
    public DataFramePercentiles percentiles(String[] columnNames, double... probabilities) {
        Objects.requireNonNull(columnNames, "columnNames");
        return computePercentiles(columnNames, probabilities);
    }

    private DataFramePercentiles computePercentiles(String[] columnNames, double... probabilities) {
        Objects.requireNonNull(probabilities, "probabilities");
        if (probabilities.length == 0)
            throw new IllegalArgumentException("At least one percentile probability is required");

        LinkedHashMap<Double, Boolean> requested = new LinkedHashMap<>();
        for (double probability : probabilities) {
            if (!Double.isFinite(probability) || probability < 0.0 || probability > 1.0)
                throw new IllegalArgumentException("Percentile probability must be finite and in [0, 1]");
            double normalized = probability == 0.0 ? 0.0 : probability;
            if (requested.putIfAbsent(normalized, Boolean.TRUE) != null)
                throw new IllegalArgumentException("Duplicate percentile probability: " + normalized);
        }

        java.util.List<Double> orderedProbabilities = java.util.List.copyOf(requested.keySet());
        LinkedHashMap<String, Map<Double, java.util.Optional<Number>>> summaries = new LinkedHashMap<>();
        if (columnNames == null || columnNames.length == 0) {
            for (Series series : columns.values()) {
                if (series.dataType() == DataType.INT64 || series.dataType() == DataType.FLOAT64 || series.dataType() == DataType.DECIMAL)
                    summaries.put(series.name(), percentileValues(series, orderedProbabilities));
            }
        } else {
            for (String name : columnNames) {
                Series series = column(name);
                if (series.dataType() != DataType.INT64 && series.dataType() != DataType.FLOAT64 && series.dataType() != DataType.DECIMAL)
                    throw new IllegalArgumentException("Percentiles require a numeric column: " + name);
                if (summaries.putIfAbsent(name, percentileValues(series, orderedProbabilities)) != null)
                    throw new IllegalArgumentException("Duplicate percentile column: " + name);
            }
        }
        return new DataFramePercentiles(summaries, orderedProbabilities);
    }

    private static Map<Double, java.util.Optional<Number>> percentileValues(
            Series series, java.util.List<Double> probabilities) {
        double[] requested = probabilities.stream().mapToDouble(Double::doubleValue).toArray();
        java.util.List<java.util.Optional<Number>> results = series.quantiles(requested);
        LinkedHashMap<Double, java.util.Optional<Number>> values = new LinkedHashMap<>();
        for (int i = 0; i < requested.length; i++) values.put(requested[i], results.get(i));
        return values;
    }

    public List<String> columnNames(){return List.copyOf(columns.keySet());} public List<Series> columns(){return List.copyOf(columns.values());}
    public boolean hasColumn(String name){return columns.containsKey(name);}
    public Series column(String name){Series value=columns.get(Objects.requireNonNull(name));if(value==null)throw new IllegalArgumentException("Unknown column: "+name);return value;}
    public Row row(int index){checkRow(index);return new Row(this,index);}
    /** Concatenates frames vertically; every frame must have identical ordered names and types. */
    public static DataFrame concat(DataFrame... frames) {
        Objects.requireNonNull(frames, "frames");
        if (frames.length == 0) throw new IllegalArgumentException("At least one frame is required");
        DataFrame first = Objects.requireNonNull(frames[0], "frames[0]");
        long totalRows = 0;
        for (int i = 0; i < frames.length; i++) {
            DataFrame frame = Objects.requireNonNull(frames[i], "frames[" + i + "]");
            if (!frame.columnNames().equals(first.columnNames()))
                throw new IllegalArgumentException("Schema mismatch at frame " + i + ": expected "
                        + first.columnNames() + " but got " + frame.columnNames());
            for (String name : first.columnNames())
                if (frame.column(name).dataType() != first.column(name).dataType())
                    throw new IllegalArgumentException("Type mismatch for column '" + name + "'");
            totalRows = Math.addExact(totalRows, frame.rowCount);
        }
        if (first.columnCount() == 0) {
            if (totalRows > Integer.MAX_VALUE) throw new ArithmeticException("Concatenated row count exceeds int capacity");
            return new DataFrame(Map.of(), (int) totalRows);
        }
        List<Series> combined = new java.util.ArrayList<>();
        for (String name : first.columnNames()) {
            List<Series> parts = new java.util.ArrayList<>(frames.length);
            for (DataFrame frame : frames) parts.add(frame.column(name));
            combined.add(new Series(name, ColumnOps.concat(parts)));
        }
        return DataFrame.of(combined.toArray(Series[]::new));
    }

    /**
     * Joins on identically named key columns. Null keys never match, following SQL semantics.
     * Output order is left-major for INNER/LEFT/FULL_OUTER and right-major for RIGHT;
     * FULL_OUTER appends unmatched right rows in their original order.
     * Conflicting right-side non-key columns receive a _right suffix.
     */
    public DataFrame join(DataFrame right, JoinType type, String... keyColumns) {
        Objects.requireNonNull(right, "right");
        Objects.requireNonNull(type, "type");
        Objects.requireNonNull(keyColumns, "keyColumns");
        if (keyColumns.length == 0) throw new IllegalArgumentException("At least one join key is required");
        String[] keys = keyColumns.clone();
        java.util.LinkedHashSet<String> unique = new java.util.LinkedHashSet<>();
        for (String key : keys) {
            column(key);
            right.column(key);
            if (!unique.add(key)) throw new IllegalArgumentException("Duplicate join key: " + key);
            if (column(key).dataType() != right.column(key).dataType())
                throw new IllegalArgumentException("Join key type mismatch for '" + key + "'");
        }

        Map<List<Object>, IntArrayBuilder> rightIndex = index(right, keys);
        Map<List<Object>, IntArrayBuilder> leftIndex = type == JoinType.RIGHT ? index(this, keys) : Map.of();
        IntArrayBuilder leftRows = new IntArrayBuilder();
        IntArrayBuilder rightRows = new IntArrayBuilder();
        boolean[] matchedRight = new boolean[right.rowCount];

        if (type == JoinType.RIGHT) {
            for (int r = 0; r < right.rowCount; r++) {
                List<Object> key = joinKey(right, keys, r);
                IntArrayBuilder matches = key == null ? null : leftIndex.get(key);
                if (matches == null) {
                    leftRows.add(-1); rightRows.add(r);
                } else {
                    for (int i = 0; i < matches.size(); i++) { leftRows.add(matches.get(i)); rightRows.add(r); }
                }
            }
        } else {
            for (int l = 0; l < rowCount; l++) {
                List<Object> key = joinKey(this, keys, l);
                IntArrayBuilder matches = key == null ? null : rightIndex.get(key);
                if (matches == null) {
                    if (type == JoinType.LEFT || type == JoinType.FULL_OUTER) {
                        leftRows.add(l); rightRows.add(-1);
                    }
                } else {
                    for (int i = 0; i < matches.size(); i++) {
                        int r = matches.get(i);
                        leftRows.add(l); rightRows.add(r); matchedRight[r] = true;
                    }
                }
            }
            if (type == JoinType.FULL_OUTER)
                for (int r = 0; r < right.rowCount; r++)
                    if (!matchedRight[r]) { leftRows.add(-1); rightRows.add(r); }
        }

        int outputRows = leftRows.size();
        LinkedHashMap<String, Series> output = new LinkedHashMap<>();
        for (String name : columnNames()) {
            Column values = unique.contains(name)
                    ? ColumnOps.takeCoalesced(column(name).values(), right.column(name).values(),
                            leftRows.values(), rightRows.values(), outputRows)
                    : ColumnOps.takeNullable(column(name).values(), leftRows.values(), outputRows);
            output.put(name, new Series(name, values));
        }
        for (String name : right.columnNames()) {
            if (unique.contains(name)) continue;
            String outputName = name;
            if (output.containsKey(outputName)) {
                outputName = name + "_right";
                int suffix = 2;
                while (output.containsKey(outputName)) outputName = name + "_right" + suffix++;
            }
            output.put(outputName, new Series(outputName,
                    ColumnOps.takeNullable(right.column(name).values(), rightRows.values(), outputRows)));
        }
        return DataFrame.of(output.values().toArray(Series[]::new));
    }

    private static Map<List<Object>, IntArrayBuilder> index(DataFrame frame, String[] keys) {
        Map<List<Object>, IntArrayBuilder> result = new LinkedHashMap<>();
        for (int row = 0; row < frame.rowCount; row++) {
            List<Object> key = joinKey(frame, keys, row);
            if (key != null) result.computeIfAbsent(key, ignored -> new IntArrayBuilder()).add(row);
        }
        return result;
    }

    /** Growable primitive row-index buffer used while planning join output. */
    private static final class IntArrayBuilder {
        private int[] values = new int[8];
        private int size;

        void add(int value) {
            if (size == values.length) values = Arrays.copyOf(values, Math.max(8, size * 2));
            values[size++] = value;
        }

        int size() {
            return size;
        }

        int get(int index) {
            if (index < 0 || index >= size) throw new IndexOutOfBoundsException(index);
            return values[index];
        }

        /**
         * Returns the backing buffer for read-only consumption up to {@link #size()}.
         * The builder is no longer mutated after join planning completes.
         */
        int[] values() {
            return values;
        }
    }

    private static List<Object> joinKey(DataFrame frame, String[] keys, int row) {
        List<Object> values = new java.util.ArrayList<>(keys.length);
        for (String key : keys) {
            Object value = frame.column(key).get(row);
            if (value == null) return null;
            values.add(ValueSemantics.keyValue(value));
        }
        return List.copyOf(values);
    }

    /** Returns one row for each distinct complete row, retaining first-seen order. */
    public DataFrame distinct() {
        return dropDuplicates(columnNames().toArray(String[]::new));
    }

    /**
     * Retains the first row for each key tuple. An empty subset means all columns.
     * Null values participate in keys and compare equal to other nulls.
     */
    public DataFrame dropDuplicates(String... keyColumns) {
        Objects.requireNonNull(keyColumns, "keyColumns");
        String[] keys = keyColumns.length == 0 ? columnNames().toArray(String[]::new) : keyColumns.clone();
        java.util.LinkedHashSet<String> unique = new java.util.LinkedHashSet<>();
        for (String key : keys) {
            column(key);
            if (!unique.add(key)) throw new IllegalArgumentException("Duplicate distinct key: " + key);
        }
        Map<List<Object>, Integer> firstRows = new LinkedHashMap<>();
        for (int row = 0; row < rowCount; row++)
            firstRows.putIfAbsent(RowKey.of(this, keys, row), row);
        return take(firstRows.values().stream().mapToInt(Integer::intValue).toArray());
    }

    /**
     * Counts each value, including null, in first-seen order. The result columns
     * are "value" (with the source logical type) and "count" (INT64).
     */
    public DataFrame valueCounts(String columnName) {
        Series values = column(columnName);
        Map<List<Object>, Integer> positions = new LinkedHashMap<>();
        List<Integer> firstRows = new java.util.ArrayList<>();
        List<Long> counts = new java.util.ArrayList<>();
        String[] key = {columnName};
        for (int row = 0; row < rowCount; row++) {
            List<Object> tuple = RowKey.of(this, key, row);
            Integer position = positions.get(tuple);
            if (position == null) {
                positions.put(tuple, firstRows.size());
                firstRows.add(row);
                counts.add(1L);
            } else {
                counts.set(position, Math.addExact(counts.get(position), 1L));
            }
        }
        int[] selection = firstRows.stream().mapToInt(Integer::intValue).toArray();
        long[] countValues = new long[counts.size()];
        for (int i = 0; i < counts.size(); i++) countValues[i] = counts.get(i);
        return DataFrame.of(
                new Series("value", values.take(selection).values()),
                Series.of("count", countValues));
    }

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
    /** Returns a nullable BOOLEAN mask that is true where the selected column is null. */
    public BooleanColumn isNull(String name) {
        Series values = column(name);
        java.util.BitSet mask = new java.util.BitSet(rowCount);
        for (int row = 0; row < rowCount; row++) if (values.isNull(row)) mask.set(row);
        return BooleanColumn.fromBitmaps(mask, new java.util.BitSet(), rowCount);
    }

    /** Returns a nullable BOOLEAN mask that is true where the selected column is not null. */
    public BooleanColumn isNotNull(String name) {
        Series values = column(name);
        java.util.BitSet mask = new java.util.BitSet(rowCount);
        mask.set(0, rowCount);
        for (int row = 0; row < rowCount; row++) if (values.isNull(row)) mask.clear(row);
        return BooleanColumn.fromBitmaps(mask, new java.util.BitSet(), rowCount);
    }

    /**
     * Replaces nulls in one column, preserving its logical type and column position.
     * The replacement must have the exact boxed type of the column.
     */
    public DataFrame fillNull(String name, Object replacement) {
        Series source = column(name);
        Objects.requireNonNull(replacement, "replacement");
        return withColumn(new Series(name, ColumnOps.replace(source.values(), null, replacement)));
    }

    /**
     * Replaces values equal to target with replacement. A null target matches nulls;
     * a null replacement creates nulls. DECIMAL values use numeric equality, so
     * values with different BigDecimal scales still match.
     */
    public DataFrame replace(String name, Object target, Object replacement) {
        Series source = column(name);
        return withColumn(new Series(name, ColumnOps.replace(source.values(), target, replacement)));
    }

    /**
     * Removes rows containing nulls in any column.
     */
    public DataFrame dropNulls() {
        return dropNulls(columnNames().toArray(String[]::new));
    }

    /**
     * Removes rows containing nulls in the selected columns. With no arguments,
     * every column is checked. An empty subset retains all rows.
     */
    public DataFrame dropNulls(String... subset) {
        Objects.requireNonNull(subset, "subset");
        String[] checked = subset.clone();
        java.util.LinkedHashSet<String> unique = new java.util.LinkedHashSet<>();
        for (String name : checked) {
            column(name);
            if (!unique.add(name)) throw new IllegalArgumentException("Duplicate null-check column: " + name);
        }
        if (checked.length == 0) return this;
        java.util.BitSet selected = new java.util.BitSet(rowCount);
        for (int row = 0; row < rowCount; row++) {
            boolean complete = true;
            for (String name : checked) {
                if (column(name).isNull(row)) { complete = false; break; }
            }
            if (complete) selected.set(row);
        }
        return take(selected.stream().toArray());
    }

    public DataFrame select(String... names){Objects.requireNonNull(names);LinkedHashMap<String,Series> selected=new LinkedHashMap<>();for(String name:names){Series value=column(name);if(selected.putIfAbsent(name,value)!=null)throw new IllegalArgumentException("Duplicate selected column: "+name);}return new DataFrame(selected,rowCount);}
    public DataFrame withColumn(Series series){Objects.requireNonNull(series);if(series.size()!=rowCount)throw new IllegalArgumentException("Column '"+series.name()+"' has "+series.size()+" rows; expected "+rowCount);LinkedHashMap<String,Series> copy=new LinkedHashMap<>(columns);copy.put(series.name(),series);return new DataFrame(copy,rowCount);}
    public DataFrame drop(String... names){Objects.requireNonNull(names);LinkedHashMap<String,Series> copy=new LinkedHashMap<>(columns);for(String name:names)if(copy.remove(Objects.requireNonNull(name))==null)throw new IllegalArgumentException("Unknown column: "+name);return new DataFrame(copy,rowCount);}
    /** Null mask entries are treated as false. */
    public DataFrame filter(BooleanColumn mask){Objects.requireNonNull(mask);if(mask.size()!=rowCount)throw new IllegalArgumentException("Mask length mismatch");int count=0;for(int i=0;i<rowCount;i++)if(!mask.isNull(i)&&mask.getBoolean(i))count++;int[] indices=new int[count];for(int i=0,p=0;i<rowCount;i++)if(!mask.isNull(i)&&mask.getBoolean(i))indices[p++]=i;return take(indices);}
    public DataFrame filter(Predicate<Row> predicate){Objects.requireNonNull(predicate);java.util.BitSet selected=new java.util.BitSet(rowCount);for(int i=0;i<rowCount;i++)if(predicate.test(new Row(this,i)))selected.set(i);return take(selected.stream().toArray());}
    public DataFrame head(int count){if(count<0)throw new IllegalArgumentException("count must be >= 0");return slice(0,Math.min(count,rowCount));}
    public DataFrame tail(int count){if(count<0)throw new IllegalArgumentException("count must be >= 0");return slice(Math.max(0,rowCount-count),rowCount);}
    public DataFrame slice(int from,int to){if(from<0||to<from||to>rowCount)throw new IndexOutOfBoundsException("Invalid slice ["+from+", "+to+") for "+rowCount+" rows");int[] indices=new int[to-from];for(int i=0;i<indices.length;i++)indices[i]=from+i;return take(indices);}
    /** Stable sort; null values remain last in ascending and descending order. */
    public DataFrame sortBy(String name,boolean ascending){Series key=column(name);Integer[] order=new Integer[rowCount];for(int i=0;i<rowCount;i++)order[i]=i;Arrays.sort(order,(a,b)->{Object x=key.get(a),y=key.get(b);if(x==null)return y==null?0:1;if(y==null)return -1;int c=compare(x,y);return ascending?c:-c;});int[] indices=new int[rowCount];for(int i=0;i<rowCount;i++)indices[i]=order[i];return take(indices);}
    private DataFrame take(int[] indices){LinkedHashMap<String,Series> selected=new LinkedHashMap<>();columns.forEach((name,series)->selected.put(name,series.take(indices)));return new DataFrame(selected,indices.length);}
    @SuppressWarnings({"rawtypes","unchecked"}) private static int compare(Object a,Object b){if(a instanceof Long x&&b instanceof Long y)return Long.compare(x,y);if(a instanceof Double x&&b instanceof Double y)return Double.compare(x,y);if(a instanceof java.math.BigDecimal x&&b instanceof java.math.BigDecimal y)return x.compareTo(y);if(a instanceof Number x&&b instanceof Number y)return Double.compare(x.doubleValue(),y.doubleValue());if(a.getClass().isInstance(b)&&a instanceof Comparable c)return c.compareTo(b);throw new IllegalArgumentException("Values are not mutually comparable: "+a.getClass()+" and "+b.getClass());}
    private void checkRow(int index){if(index<0||index>=rowCount)throw new IndexOutOfBoundsException("row="+index+", size="+rowCount);}
    @Override public String toString(){return "DataFrame[rows="+rowCount+", columns="+columnNames()+"]";}
}
