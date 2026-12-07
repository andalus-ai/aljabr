package tech.kayys.aljabr.dataframe;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Immutable ordered percentile results for numeric DataFrame columns.
 * Missing values are represented by empty optionals for empty/all-null columns.
 */
public final class DataFramePercentiles {
    private final Map<String, Map<Double, Optional<Number>>> columns;
    private final List<Double> probabilities;

    DataFramePercentiles(
            Map<String, Map<Double, Optional<Number>>> columns, List<Double> probabilities) {
        Objects.requireNonNull(columns, "columns");
        this.probabilities = List.copyOf(Objects.requireNonNull(probabilities, "probabilities"));
        LinkedHashMap<String, Map<Double, Optional<Number>>> copy = new LinkedHashMap<>();
        columns.forEach((name, values) -> {
            LinkedHashMap<Double, Optional<Number>> ordered = new LinkedHashMap<>();
            Objects.requireNonNull(values, "percentile values").forEach((probability, value) ->
                    ordered.put(Objects.requireNonNull(probability, "probability"),
                            Objects.requireNonNull(value, "percentile result")));
            copy.put(Objects.requireNonNull(name, "column name"), Collections.unmodifiableMap(ordered));
        });
        this.columns = Collections.unmodifiableMap(copy);
    }

    /** Column names in source or explicitly requested order. */
    public List<String> columnNames() {
        return List.copyOf(columns.keySet());
    }

    /** Requested probabilities in caller-supplied order. */
    public List<Double> probabilities() {
        return probabilities;
    }

    /** Number of summarized columns. */
    public int size() {
        return columns.size();
    }

    public boolean isEmpty() {
        return columns.isEmpty();
    }

    /** Ordered immutable probability-to-result mapping for one column. */
    public Map<Double, Optional<Number>> column(String name) {
        Map<Double, Optional<Number>> result = columns.get(Objects.requireNonNull(name, "name"));
        if (result == null) throw new IllegalArgumentException("No percentiles for column: " + name);
        return result;
    }

    /** Returns the requested quantile; empty means the column has no non-null values. */
    public Optional<Number> quantile(String columnName, double probability) {
        Optional<Number> result = column(columnName).get(normalizeProbability(probability));
        if (result == null)
            throw new IllegalArgumentException("Probability was not requested: " + probability);
        return result;
    }

    /** Immutable ordered mapping from column name to its percentile values. */
    public Map<String, Map<Double, Optional<Number>>> columns() {
        return columns;
    }

    private static double normalizeProbability(double probability) {
        if (!Double.isFinite(probability) || probability < 0.0 || probability > 1.0)
            throw new IllegalArgumentException("Percentile probability must be finite and in [0, 1]");
        return probability == 0.0 ? 0.0 : probability;
    }
}
