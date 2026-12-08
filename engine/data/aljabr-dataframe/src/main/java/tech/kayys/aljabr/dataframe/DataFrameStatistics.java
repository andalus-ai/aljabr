package tech.kayys.aljabr.dataframe;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Ordered descriptive statistics for the numeric columns of a DataFrame.
 *
 * <p>Each column retains its own logical type and exact INT64 sum/min/max;
 * this avoids lossy coercion into a homogeneous floating-point summary table.</p>
 */
public final class DataFrameStatistics {
    private final Map<String, SeriesStatistics> columns;

    DataFrameStatistics(Map<String, SeriesStatistics> columns) {
        Objects.requireNonNull(columns, "columns");
        LinkedHashMap<String, SeriesStatistics> copy = new LinkedHashMap<>();
        columns.forEach((name, statistics) ->
                copy.put(Objects.requireNonNull(name, "column name"),
                        Objects.requireNonNull(statistics, "statistics")));
        this.columns = Collections.unmodifiableMap(copy);
    }

    /** Names in source or explicitly requested order. */
    public Set<String> columnNames() {
        return columns.keySet();
    }

    /** Number of summarized columns. */
    public int size() {
        return columns.size();
    }

    public boolean isEmpty() {
        return columns.isEmpty();
    }

    /** Returns statistics for one summarized column. */
    public SeriesStatistics column(String name) {
        SeriesStatistics result = columns.get(Objects.requireNonNull(name, "name"));
        if (result == null) throw new IllegalArgumentException("No statistics for column: " + name);
        return result;
    }

    /** Immutable ordered mapping from source column name to its statistics. */
    public Map<String, SeriesStatistics> columns() {
        return columns;
    }
}
