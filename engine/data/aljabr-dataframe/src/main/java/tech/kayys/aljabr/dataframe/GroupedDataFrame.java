package tech.kayys.aljabr.dataframe;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/** Immutable grouped view with first-seen ordering and null-aware aggregation. */
public final class GroupedDataFrame {
    private final DataFrame source;
    private final String[] keyColumns;
    private final List<Group> groups;

    GroupedDataFrame(DataFrame source, String[] keyColumns) {
        this.source = Objects.requireNonNull(source, "source");
        this.keyColumns = keyColumns.clone();
        this.groups = buildGroups();
    }

    /** Returns the grouping keys and the number of source rows in each group. */
    public DataFrame countRows() {
        long[] counts = new long[groups.size()];
        for (int i = 0; i < groups.size(); i++) counts[i] = groups.get(i).size;
        return result(new Series("row_count", LongColumn.of(counts)));
    }

    /** Counts non-null values in the selected column for each group. */
    public DataFrame count(String column) {
        Series values = source.column(column);
        long[] counts = new long[groups.size()];
        for (int group = 0; group < groups.size(); group++) {
            long count = 0;
            for (int p = 0; p < groups.get(group).size; p++)
                if (!values.isNull(groups.get(group).rows[p])) count++;
            counts[group] = count;
        }
        return result(new Series(column + "_count", LongColumn.of(counts)));
    }

    /**
     * Sums INT64 with checked overflow, or FLOAT64 with compensated accumulation.
     * Groups with no non-null values produce null.
     */
    public DataFrame sum(String column) {
        Series values = source.column(column);
        if (values.dataType() == DataType.INT64) {
            long[] sums = new long[groups.size()];
            BitSet nulls = new BitSet(groups.size());
            for (int group = 0; group < groups.size(); group++) {
                boolean found = false;
                long sum = 0;
                Group rows = groups.get(group);
                for (int p = 0; p < rows.size; p++) {
                    int row = rows.rows[p];
                    if (!values.isNull(row)) {
                        found = true;
                        sum = Math.addExact(sum, (Long) values.get(row));
                    }
                }
                sums[group] = sum;
                if (!found) nulls.set(group);
            }
            return result(new Series(column + "_sum", LongColumn.nullable(sums, nulls)));
        }
        if (values.dataType() == DataType.FLOAT64) {
            double[] sums = new double[groups.size()];
            BitSet nulls = new BitSet(groups.size());
            for (int group = 0; group < groups.size(); group++) {
                boolean found = false;
                double sum = 0.0, compensation = 0.0;
                Group rows = groups.get(group);
                for (int p = 0; p < rows.size; p++) {
                    int row = rows.rows[p];
                    if (!values.isNull(row)) {
                        found = true;
                        double adjusted = (Double) values.get(row) - compensation;
                        double next = sum + adjusted;
                        compensation = (next - sum) - adjusted;
                        sum = next;
                    }
                }
                sums[group] = sum;
                if (!found) nulls.set(group);
            }
            return result(new Series(column + "_sum", DoubleColumn.nullable(sums, nulls)));
        }
        throw new IllegalArgumentException("sum requires an INT64 or FLOAT64 column: " + column);
    }

    /** Computes a FLOAT64 arithmetic mean; all-null groups produce null. */
    public DataFrame mean(String column) {
        Series values = source.column(column);
        if (values.dataType() != DataType.INT64 && values.dataType() != DataType.FLOAT64)
            throw new IllegalArgumentException("mean requires an INT64 or FLOAT64 column: " + column);
        double[] means = new double[groups.size()];
        BitSet nulls = new BitSet(groups.size());
        for (int group = 0; group < groups.size(); group++) {
            long count = 0;
            double sum = 0.0, compensation = 0.0;
            Group rows = groups.get(group);
            for (int p = 0; p < rows.size; p++) {
                int row = rows.rows[p];
                if (!values.isNull(row)) {
                    count++;
                    double adjusted = ((Number) values.get(row)).doubleValue() - compensation;
                    double next = sum + adjusted;
                    compensation = (next - sum) - adjusted;
                    sum = next;
                }
            }
            if (count == 0) nulls.set(group);
            else means[group] = sum / count;
        }
        return result(new Series(column + "_mean", DoubleColumn.nullable(means, nulls)));
    }

    private DataFrame result(Series aggregate) {
        List<Series> output = new ArrayList<>(keyColumns.length + 1);
        int[] firstRows = new int[groups.size()];
        for (int i = 0; i < groups.size(); i++) firstRows[i] = groups.get(i).rows[0];
        for (String key : keyColumns) output.add(source.column(key).take(firstRows));
        output.add(aggregate);
        return DataFrame.of(output.toArray(Series[]::new));
    }

    private List<Group> buildGroups() {
        Map<List<Object>, Group> ordered = new LinkedHashMap<>();
        Series[] keys = new Series[keyColumns.length];
        for (int i = 0; i < keyColumns.length; i++) keys[i] = source.column(keyColumns[i]);
        for (int row = 0; row < source.rowCount(); row++) {
            List<Object> key = new ArrayList<>(keys.length);
            for (Series series : keys) key.add(series.get(row));
            List<Object> stableKey = Collections.unmodifiableList(key);
            ordered.computeIfAbsent(stableKey, ignored -> new Group()).add(row);
        }
        return List.copyOf(ordered.values());
    }

    private static final class Group {
        private int[] rows = new int[8];
        private int size;
        void add(int row) {
            if (size == rows.length) rows = java.util.Arrays.copyOf(rows, size * 2);
            rows[size++] = row;
        }
    }
}
