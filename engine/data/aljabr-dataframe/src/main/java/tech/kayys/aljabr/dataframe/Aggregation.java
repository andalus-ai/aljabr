package tech.kayys.aljabr.dataframe;

import java.util.Objects;

/**
 * Describes one typed grouped aggregation.
 *
 * <p>Use the named factories rather than constructing descriptors directly. Result
 * names are deterministic so a set of aggregations can be composed without aliases.</p>
 */
public final class Aggregation {
    enum Kind { COUNT_ROWS, COUNT, SUM, MEAN, MIN, MAX, POPULATION_VARIANCE, SAMPLE_VARIANCE, POPULATION_STANDARD_DEVIATION, SAMPLE_STANDARD_DEVIATION, MEDIAN, QUANTILE }

    private final Kind kind;
    private final String column;
    private final double probability;

    private Aggregation(Kind kind, String column, double probability) {
        this.kind = Objects.requireNonNull(kind, "kind");
        this.column = column;
        this.probability = probability;
        if (kind == Kind.COUNT_ROWS) {
            if (column != null) throw new IllegalArgumentException("countRows does not accept a column");
        } else if (column == null || column.isBlank()) {
            throw new IllegalArgumentException("An aggregation column is required");
        }
        if (kind == Kind.QUANTILE
                && (!Double.isFinite(probability) || probability < 0.0 || probability > 1.0)) {
            throw new IllegalArgumentException("Quantile probability must be finite and in [0, 1]");
        }
    }

    /** Counts all rows in each group. The result column is {@code row_count}. */
    public static Aggregation countRows() {
        return new Aggregation(Kind.COUNT_ROWS, null, Double.NaN);
    }

    /** Counts non-null values. The result column is {@code <column>_count}. */
    public static Aggregation count(String column) {
        return new Aggregation(Kind.COUNT, column, Double.NaN);
    }

    /** Sums an INT64, FLOAT64, or DECIMAL column. The result column is {@code <column>_sum}. */
    public static Aggregation sum(String column) {
        return new Aggregation(Kind.SUM, column, Double.NaN);
    }

    /** Computes a FLOAT64 arithmetic mean for INT64, FLOAT64, or DECIMAL input. The result column is {@code <column>_mean}. */
    public static Aggregation mean(String column) {
        return new Aggregation(Kind.MEAN, column, Double.NaN);
    }

    /** Returns the minimum non-null numeric value in each group. */
    public static Aggregation min(String column) {
        return new Aggregation(Kind.MIN, column, Double.NaN);
    }

    /** Returns the maximum non-null numeric value in each group. */
    public static Aggregation max(String column) {
        return new Aggregation(Kind.MAX, column, Double.NaN);
    }

    /** Computes population variance. The result column is {@code <column>_population_variance}. */
    public static Aggregation populationVariance(String column) {
        return new Aggregation(Kind.POPULATION_VARIANCE, column, Double.NaN);
    }

    /** Computes sample variance. The result column is {@code <column>_sample_variance}. */
    public static Aggregation sampleVariance(String column) {
        return new Aggregation(Kind.SAMPLE_VARIANCE, column, Double.NaN);
    }

    /** Computes population standard deviation. The result column is {@code <column>_population_standard_deviation}. */
    public static Aggregation populationStandardDeviation(String column) {
        return new Aggregation(Kind.POPULATION_STANDARD_DEVIATION, column, Double.NaN);
    }

    /** Computes sample standard deviation. The result column is {@code <column>_sample_standard_deviation}. */
    public static Aggregation sampleStandardDeviation(String column) {
        return new Aggregation(Kind.SAMPLE_STANDARD_DEVIATION, column, Double.NaN);
    }

    /** Computes the median. The result column is {@code <column>_median}. */
    public static Aggregation median(String column) {
        return new Aggregation(Kind.MEDIAN, column, 0.5);
    }

    /** Computes a linearly interpolated quantile. The result column is {@code <column>_quantile}. */
    public static Aggregation quantile(String column, double probability) {
        return new Aggregation(Kind.QUANTILE, column, probability);
    }

    String resultName() {
        return switch (kind) {
            case COUNT_ROWS -> "row_count";
            case COUNT -> column + "_count";
            case SUM -> column + "_sum";
            case MEAN -> column + "_mean";
            case MIN -> column + "_min";
            case MAX -> column + "_max";
            case POPULATION_VARIANCE -> column + "_population_variance";
            case SAMPLE_VARIANCE -> column + "_sample_variance";
            case POPULATION_STANDARD_DEVIATION -> column + "_population_standard_deviation";
            case SAMPLE_STANDARD_DEVIATION -> column + "_sample_standard_deviation";
            case MEDIAN -> column + "_median";
            case QUANTILE -> column + "_quantile";
        };
    }

    Kind kind() { return kind; }
    String column() { return column; }
    double probability() { return probability; }
}
