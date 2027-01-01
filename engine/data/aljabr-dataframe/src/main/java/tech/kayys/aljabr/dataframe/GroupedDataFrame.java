package tech.kayys.aljabr.dataframe;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import tech.kayys.aljabr.numerics.CompensatedSum;
import tech.kayys.aljabr.numerics.NonFinitePolicy;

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
     * Sums INT64 with checked overflow, FLOAT64 with compensated accumulation,
     * or DECIMAL exactly. Groups with no non-null values produce null.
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
        if (values.dataType() == DataType.DECIMAL) {
            java.math.BigDecimal[] sums = new java.math.BigDecimal[groups.size()];
            BitSet nulls = new BitSet(groups.size());
            for (int group = 0; group < groups.size(); group++) {
                boolean found = false;
                java.math.BigDecimal sum = java.math.BigDecimal.ZERO;
                Group rows = groups.get(group);
                for (int p = 0; p < rows.size; p++) {
                    int row = rows.rows[p];
                    if (!values.isNull(row)) {
                        found = true;
                        sum = sum.add((java.math.BigDecimal) values.get(row));
                    }
                }
                sums[group] = found ? sum : null;
                if (!found) nulls.set(group);
            }
            return result(new Series(column + "_sum", DecimalColumn.nullable(sums)));
        }
        if (values.dataType() == DataType.FLOAT64) {
            double[] sums = new double[groups.size()];
            BitSet nulls = new BitSet(groups.size());
            for (int group = 0; group < groups.size(); group++) {
                boolean found = false;
                CompensatedSum sum = new CompensatedSum(NonFinitePolicy.ALLOW);
                Group rows = groups.get(group);
                for (int p = 0; p < rows.size; p++) {
                    int row = rows.rows[p];
                    if (!values.isNull(row)) {
                        found = true;
                        sum.add((Double) values.get(row));
                    }
                }
                sums[group] = sum.value();
                if (!found) nulls.set(group);
            }
            return result(new Series(column + "_sum", DoubleColumn.nullable(sums, nulls)));
        }
        throw new IllegalArgumentException("sum requires an INT64, FLOAT64, or DECIMAL column: " + column);
    }

    /** Computes a FLOAT64 arithmetic mean; all-null groups produce null. */
    public DataFrame mean(String column) {
        Series values = source.column(column);
        if (values.dataType() != DataType.INT64 && values.dataType() != DataType.FLOAT64
                && values.dataType() != DataType.DECIMAL)
            throw new IllegalArgumentException("mean requires an INT64, FLOAT64, or DECIMAL column: " + column);
        double[] means = new double[groups.size()];
        BitSet nulls = new BitSet(groups.size());
        for (int group = 0; group < groups.size(); group++) {
            long count = 0;
            Group rows = groups.get(group);
            if (values.dataType() == DataType.DECIMAL) {
                java.math.BigDecimal sum = java.math.BigDecimal.ZERO;
                for (int p = 0; p < rows.size; p++) {
                    int row = rows.rows[p];
                    if (!values.isNull(row)) {
                        count++;
                        sum = sum.add((java.math.BigDecimal) values.get(row));
                    }
                }
                if (count == 0) nulls.set(group);
                else means[group] = decimalMean(sum, count);
            } else {
                CompensatedSum sum = new CompensatedSum(NonFinitePolicy.ALLOW);
                for (int p = 0; p < rows.size; p++) {
                    int row = rows.rows[p];
                    if (!values.isNull(row)) {
                        count++;
                        sum.add(((Number) values.get(row)).doubleValue());
                    }
                }
                if (count == 0) nulls.set(group);
                else means[group] = sum.value() / count;
            }
        }
        return result(new Series(column + "_mean", DoubleColumn.nullable(means, nulls)));
    }

    /** Returns the minimum non-null numeric value in each group. */
    public DataFrame min(String column) { return groupedMinMax(column, false); }

    /** Returns the maximum non-null numeric value in each group. */
    public DataFrame max(String column) { return groupedMinMax(column, true); }

    private DataFrame groupedMinMax(String column, boolean maximum) {
        Series values = source.column(column);
        if (values.dataType() != DataType.INT64 && values.dataType() != DataType.FLOAT64
                && values.dataType() != DataType.DECIMAL)
            throw new IllegalArgumentException((maximum ? "max" : "min")
                    + " requires an INT64, FLOAT64, or DECIMAL column: " + column);
        Object[] selected = new Object[groups.size()];
        BitSet nulls = new BitSet(groups.size());
        for (int groupIndex = 0; groupIndex < groups.size(); groupIndex++) {
            Group group = groups.get(groupIndex);
            Object best = null;
            for (int position = 0; position < group.size; position++) {
                int row = group.rows[position];
                if (values.isNull(row)) continue;
                Object candidate = values.get(row);
                if (best == null || (maximum ? compareNumeric(candidate, best, values.dataType()) > 0
                        : compareNumeric(candidate, best, values.dataType()) < 0)) best = candidate;
            }
            selected[groupIndex] = best;
            if (best == null) nulls.set(groupIndex);
        }
        Series aggregate;
        if (values.dataType() == DataType.INT64) {
            long[] output = new long[groups.size()];
            for (int i = 0; i < output.length; i++) if (selected[i] != null) output[i] = (Long) selected[i];
            aggregate = new Series(column + (maximum ? "_max" : "_min"), LongColumn.nullable(output, nulls));
        } else if (values.dataType() == DataType.FLOAT64) {
            double[] output = new double[groups.size()];
            for (int i = 0; i < output.length; i++) if (selected[i] != null) output[i] = (Double) selected[i];
            aggregate = new Series(column + (maximum ? "_max" : "_min"), DoubleColumn.nullable(output, nulls));
        } else {
            java.math.BigDecimal[] output = new java.math.BigDecimal[groups.size()];
            for (int i = 0; i < output.length; i++) output[i] = (java.math.BigDecimal) selected[i];
            aggregate = new Series(column + (maximum ? "_max" : "_min"), DecimalColumn.nullable(output));
        }
        return result(aggregate);
    }

    private static int compareNumeric(Object left, Object right, DataType type) {
        return switch (type) {
            case INT64 -> Long.compare((Long) left, (Long) right);
            case FLOAT64 -> Double.compare((Double) left, (Double) right);
            case DECIMAL -> ((java.math.BigDecimal) left).compareTo((java.math.BigDecimal) right);
            default -> throw new IllegalArgumentException("Unsupported numeric type: " + type);
        };
    }

    /** Computes population variance independently for each group; all-null groups produce null. */
    public DataFrame populationVariance(String column) {
        return groupedVariance(column, false);
    }

    /** Computes sample variance independently for each group; groups with fewer than two values produce null. */
    public DataFrame sampleVariance(String column) {
        return groupedVariance(column, true);
    }

    /** Computes population standard deviation independently for each group. */
    public DataFrame populationStandardDeviation(String column) {
        return groupedStandardDeviation(column, false);
    }

    /** Computes sample standard deviation independently for each group. */
    public DataFrame sampleStandardDeviation(String column) {
        return groupedStandardDeviation(column, true);
    }

    private DataFrame groupedStandardDeviation(String column, boolean sample) {
        DataFrame variance = groupedVariance(column, sample);
        return standardDeviationFromVariance(variance, column, sample);
    }

    private DataFrame standardDeviationFromVariance(DataFrame variance, String column, boolean sample) {
        String varianceName = column + (sample ? "_sample_variance" : "_population_variance");
        String resultName = column + (sample ? "_sample_standard_deviation" : "_population_standard_deviation");
        Series values = variance.column(varianceName);
        double[] output = new double[values.size()];
        BitSet nulls = new BitSet(values.size());
        for (int i = 0; i < values.size(); i++) {
            if (values.isNull(i)) nulls.set(i);
            else output[i] = Math.sqrt((Double) values.get(i));
        }
        return variance.withColumn(new Series(resultName, DoubleColumn.nullable(output, nulls)))
                .drop(varianceName);
    }

    private DataFrame groupedVariance(String column, boolean sample) {
        Series values = source.column(column);
        if (values.dataType() != DataType.INT64 && values.dataType() != DataType.FLOAT64
                && values.dataType() != DataType.DECIMAL)
            throw new IllegalArgumentException("variance requires an INT64, FLOAT64, or DECIMAL column: " + column);
        double[] output = new double[groups.size()];
        BitSet nulls = new BitSet(groups.size());
        for (int group = 0; group < groups.size(); group++) {
            SeriesStatistics statistics = values.take(groups.get(group).selection()).statistics();
            java.util.OptionalDouble variance = sample
                    ? statistics.sampleVariance() : statistics.populationVariance();
            if (variance.isPresent()) output[group] = variance.getAsDouble();
            else nulls.set(group);
        }
        return result(new Series(column + (sample ? "_sample_variance" : "_population_variance"),
                DoubleColumn.nullable(output, nulls)));
    }

    /**
     * Computes a linearly interpolated quantile independently for each group.
     * Null values are excluded; groups with no non-null values produce null.
     * INT64 interpolation and DECIMAL input produce DECIMAL results; exact
     * INT64 observations remain INT64 and FLOAT64 inputs retain FLOAT64 output.
     */
    public DataFrame quantile(String column, double probability) {
        return quantile(column, probability, column + "_quantile");
    }

    private DataFrame quantile(String column, double probability, String resultName) {
        if (!Double.isFinite(probability) || probability < 0.0 || probability > 1.0)
            throw new IllegalArgumentException("Quantile probability must be finite and in [0, 1]");
        for (String key : keyColumns)
            if (key.equals(resultName))
                throw new IllegalArgumentException("Quantile result column conflicts with grouping key: " + resultName);
        Series values = source.column(column);
        if (values.dataType() != DataType.INT64 && values.dataType() != DataType.FLOAT64
                && values.dataType() != DataType.DECIMAL)
            throw new IllegalArgumentException("quantile requires an INT64, FLOAT64, or DECIMAL column: " + column);

        List<java.util.Optional<Number>> results = new ArrayList<>(groups.size());
        boolean hasInterpolatedOrFloating = values.dataType() == DataType.FLOAT64;
        boolean hasDecimal = values.dataType() == DataType.DECIMAL;
        for (Group group : groups) {
            java.util.Optional<Number> value = values.take(group.selection()).quantile(probability);
            results.add(value);
            if (value.isPresent() && value.get() instanceof java.math.BigDecimal) hasDecimal = true;
            if (value.isPresent() && !(value.get() instanceof Long)) hasInterpolatedOrFloating = true;
        }

        BitSet nulls = new BitSet(groups.size());
        if (hasDecimal) {
            java.math.BigDecimal[] output = new java.math.BigDecimal[groups.size()];
            for (int group = 0; group < groups.size(); group++) {
                if (results.get(group).isPresent()) output[group] = decimalValue(results.get(group).get());
                else nulls.set(group);
            }
            return result(new Series(resultName, DecimalColumn.nullable(output)));
        }
        if (!hasInterpolatedOrFloating) {
            long[] output = new long[groups.size()];
            for (int group = 0; group < groups.size(); group++) {
                if (results.get(group).isPresent()) output[group] = results.get(group).get().longValue();
                else nulls.set(group);
            }
            return result(new Series(resultName, LongColumn.nullable(output, nulls)));
        }

        double[] output = new double[groups.size()];
        for (int group = 0; group < groups.size(); group++) {
            if (results.get(group).isPresent()) output[group] = results.get(group).get().doubleValue();
            else nulls.set(group);
        }
        return result(new Series(resultName, DoubleColumn.nullable(output, nulls)));
    }

    /**
     * Computes several quantiles per group, sorting each group's values only once.
     * Output columns are named <column>_quantile_<probability>, in the supplied
     * probability order. Duplicate probabilities are rejected.
     */
    public DataFrame quantiles(String column, double... probabilities) {
        Objects.requireNonNull(probabilities, "probabilities");
        if (probabilities.length == 0)
            throw new IllegalArgumentException("At least one quantile probability is required");
        double[] requested = probabilities.clone();
        java.util.LinkedHashSet<Double> unique = new java.util.LinkedHashSet<>();
        for (int i = 0; i < requested.length; i++) {
            double probability = requested[i];
            if (!Double.isFinite(probability) || probability < 0.0 || probability > 1.0)
                throw new IllegalArgumentException("Quantile probability must be finite and in [0, 1]");
            requested[i] = probability == 0.0 ? 0.0 : probability;
            if (!unique.add(requested[i]))
                throw new IllegalArgumentException("Duplicate quantile probability: " + requested[i]);
        }

        Series values = source.column(column);
        if (values.dataType() != DataType.INT64 && values.dataType() != DataType.FLOAT64
                && values.dataType() != DataType.DECIMAL)
            throw new IllegalArgumentException("quantiles requires an INT64, FLOAT64, or DECIMAL column: " + column);

        List<List<java.util.Optional<Number>>> byGroup = new ArrayList<>(groups.size());
        for (Group group : groups)
            byGroup.add(values.take(group.selection()).quantiles(requested));

        List<Series> output = groupedKeys();
        for (int percentile = 0; percentile < requested.length; percentile++) {
            boolean floating = values.dataType() == DataType.FLOAT64;
            boolean decimal = values.dataType() == DataType.DECIMAL;
            for (List<java.util.Optional<Number>> groupResults : byGroup) {
                java.util.Optional<Number> value = groupResults.get(percentile);
                if (value.isPresent() && value.get() instanceof java.math.BigDecimal) decimal = true;
                if (value.isPresent() && !(value.get() instanceof Long)) {
                    floating = true;
                    break;
                }
            }

            String resultName = column + "_quantile_" + Double.toString(requested[percentile]);
            for (String key : keyColumns)
                if (key.equals(resultName))
                    throw new IllegalArgumentException("Quantile result column conflicts with grouping key: " + resultName);
            BitSet nulls = new BitSet(groups.size());
            if (decimal) {
                java.math.BigDecimal[] resultValues = new java.math.BigDecimal[groups.size()];
                for (int group = 0; group < groups.size(); group++) {
                    java.util.Optional<Number> value = byGroup.get(group).get(percentile);
                    if (value.isPresent()) resultValues[group] = decimalValue(value.get());
                    else nulls.set(group);
                }
                output.add(new Series(resultName, DecimalColumn.nullable(resultValues)));
            } else if (floating) {
                double[] resultValues = new double[groups.size()];
                for (int group = 0; group < groups.size(); group++) {
                    java.util.Optional<Number> value = byGroup.get(group).get(percentile);
                    if (value.isPresent()) resultValues[group] = value.get().doubleValue();
                    else nulls.set(group);
                }
                output.add(new Series(resultName, DoubleColumn.nullable(resultValues, nulls)));
            } else {
                long[] resultValues = new long[groups.size()];
                for (int group = 0; group < groups.size(); group++) {
                    java.util.Optional<Number> value = byGroup.get(group).get(percentile);
                    if (value.isPresent()) resultValues[group] = value.get().longValue();
                    else nulls.set(group);
                }
                output.add(new Series(resultName, LongColumn.nullable(resultValues, nulls)));
            }
        }
        return DataFrame.of(output.toArray(Series[]::new));
    }

    private static java.math.BigDecimal decimalValue(Number value) {
        if (value instanceof java.math.BigDecimal decimal) return decimal;
        if (value instanceof Long integer) return java.math.BigDecimal.valueOf(integer);
        throw new IllegalArgumentException("Expected an exact DECIMAL quantile result, got " + value.getClass());
    }

    private List<Series> groupedKeys() {
        List<Series> output = new ArrayList<>(keyColumns.length);
        int[] firstRows = new int[groups.size()];
        for (int i = 0; i < groups.size(); i++) firstRows[i] = groups.get(i).rows[0];
        for (String key : keyColumns) output.add(source.column(key).take(firstRows));
        return output;
    }

    /**
     * Computes several aggregations over this grouped view in one result frame.
     * The existing group index is reused; input and grouping order are preserved.
     * Each descriptor contributes exactly one output column.
     */
    public DataFrame aggregate(Aggregation... aggregations) {
        Objects.requireNonNull(aggregations, "aggregations");
        if (aggregations.length == 0)
            throw new IllegalArgumentException("At least one aggregation is required");

        Aggregation[] requested = aggregations.clone();
        Series[] inputs = new Series[requested.length];
        java.util.Set<String> names = new java.util.LinkedHashSet<>(List.of(keyColumns));
        for (int i = 0; i < requested.length; i++) {
            Aggregation aggregation = Objects.requireNonNull(requested[i], "aggregation");
            if (!names.add(aggregation.resultName()))
                throw new IllegalArgumentException("Duplicate aggregation result column: " + aggregation.resultName());
            if (aggregation.kind() == Aggregation.Kind.COUNT_ROWS) continue;
            Series values = source.column(aggregation.column());
            if (aggregation.kind() != Aggregation.Kind.COUNT
                    && values.dataType() != DataType.INT64 && values.dataType() != DataType.FLOAT64
                    && values.dataType() != DataType.DECIMAL)
                throw new IllegalArgumentException(aggregation.kind().name().toLowerCase()
                        + " requires an INT64, FLOAT64, or DECIMAL column: " + aggregation.column());
            inputs[i] = values;
        }

        int groupCount = groups.size();
        int aggregationCount = requested.length;
        long[][] counts = new long[aggregationCount][groupCount];
        long[][] integerSums = new long[aggregationCount][groupCount];
        java.math.BigDecimal[][] decimalSums = new java.math.BigDecimal[aggregationCount][groupCount];
        CompensatedSum[][] floatingSums = new CompensatedSum[aggregationCount][groupCount];
        Object[][] extrema = new Object[aggregationCount][groupCount];
        for (int aggregation = 0; aggregation < aggregationCount; aggregation++) {
            Aggregation descriptor = requested[aggregation];
            if ((descriptor.kind() == Aggregation.Kind.SUM
                    && inputs[aggregation].dataType() == DataType.FLOAT64)
                    || descriptor.kind() == Aggregation.Kind.MEAN) {
                for (int group = 0; group < groupCount; group++)
                    floatingSums[aggregation][group] = new CompensatedSum(NonFinitePolicy.ALLOW);
            }
        }

        // Scalar aggregates share one traversal of each group's row indexes.
        // Order-statistic operations need a separate pass because they must sort values.
        for (int groupIndex = 0; groupIndex < groupCount; groupIndex++) {
            Group group = groups.get(groupIndex);
            for (int position = 0; position < group.size; position++) {
                int row = group.rows[position];
                for (int aggregationIndex = 0; aggregationIndex < aggregationCount; aggregationIndex++) {
                    Aggregation descriptor = requested[aggregationIndex];
                    switch (descriptor.kind()) {
                        case COUNT_ROWS, POPULATION_VARIANCE, SAMPLE_VARIANCE, POPULATION_STANDARD_DEVIATION, SAMPLE_STANDARD_DEVIATION, MEDIAN, QUANTILE -> { }
                        case MIN, MAX -> {
                            Series values = inputs[aggregationIndex];
                            if (values.isNull(row)) continue;
                            Object candidate = values.get(row);
                            Object current = extrema[aggregationIndex][groupIndex];
                            if (current == null || (descriptor.kind() == Aggregation.Kind.MIN
                                    ? compareNumeric(candidate, current, values.dataType()) < 0
                                    : compareNumeric(candidate, current, values.dataType()) > 0))
                                extrema[aggregationIndex][groupIndex] = candidate;
                        }
                        case COUNT -> {
                            if (!inputs[aggregationIndex].isNull(row)) counts[aggregationIndex][groupIndex]++;
                        }
                        case SUM, MEAN -> {
                            Series values = inputs[aggregationIndex];
                            if (values.isNull(row)) continue;
                            counts[aggregationIndex][groupIndex]++;
                            if (descriptor.kind() == Aggregation.Kind.SUM
                                    && values.dataType() == DataType.INT64) {
                                integerSums[aggregationIndex][groupIndex] = Math.addExact(
                                        integerSums[aggregationIndex][groupIndex], (Long) values.get(row));
                            } else if (values.dataType() == DataType.DECIMAL) {
                                java.math.BigDecimal current = decimalSums[aggregationIndex][groupIndex];
                                decimalSums[aggregationIndex][groupIndex] =
                                        (current == null ? java.math.BigDecimal.ZERO : current)
                                                .add((java.math.BigDecimal) values.get(row));
                            } else {
                                floatingSums[aggregationIndex][groupIndex]
                                        .add(((Number) values.get(row)).doubleValue());
                            }
                        }
                    }
                }
            }
        }

        List<Series> output = groupedKeys();
        // Cache each variance within this aggregate call, including when standard
        // deviation is requested before variance.
        java.util.Map<String, DataFrame> populationVariances = new java.util.HashMap<>();
        java.util.Map<String, DataFrame> sampleVariances = new java.util.HashMap<>();
        for (int aggregationIndex = 0; aggregationIndex < aggregationCount; aggregationIndex++) {
            Aggregation descriptor = requested[aggregationIndex];
            String resultName = descriptor.resultName();
            switch (descriptor.kind()) {
                case COUNT_ROWS -> {
                    long[] values = new long[groupCount];
                    for (int group = 0; group < groupCount; group++) values[group] = groups.get(group).size;
                    output.add(new Series(resultName, LongColumn.of(values)));
                }
                case COUNT -> output.add(new Series(resultName, LongColumn.of(counts[aggregationIndex])));
                case SUM -> {
                    if (inputs[aggregationIndex].dataType() == DataType.INT64) {
                        output.add(new Series(resultName, LongColumn.nullable(integerSums[aggregationIndex],
                                emptyResultMask(counts[aggregationIndex]))));
                    } else if (inputs[aggregationIndex].dataType() == DataType.DECIMAL) {
                        java.math.BigDecimal[] values = new java.math.BigDecimal[groupCount];
                        for (int group = 0; group < groupCount; group++)
                            values[group] = decimalSums[aggregationIndex][group];
                        BitSet nulls = emptyResultMask(counts[aggregationIndex]);
                        for (int group = 0; group < groupCount; group++)
                            if (nulls.get(group)) values[group] = null;
                        output.add(new Series(resultName, DecimalColumn.nullable(values)));
                    } else {
                        double[] values = new double[groupCount];
                        for (int group = 0; group < groupCount; group++)
                            values[group] = floatingSums[aggregationIndex][group].value();
                        output.add(new Series(resultName, DoubleColumn.nullable(values,
                                emptyResultMask(counts[aggregationIndex]))));
                    }
                }
                case MIN, MAX -> output.add(extremaSeries(resultName, inputs[aggregationIndex].dataType(),
                        extrema[aggregationIndex]));
                case MEAN -> {
                    double[] values = new double[groupCount];
                    BitSet nulls = emptyResultMask(counts[aggregationIndex]);
                    for (int group = 0; group < groupCount; group++) {
                        if (nulls.get(group)) continue;
                        if (inputs[aggregationIndex].dataType() == DataType.DECIMAL) {
                            values[group] = decimalMean(decimalSums[aggregationIndex][group],
                                    counts[aggregationIndex][group]);
                        } else {
                            values[group] = floatingSums[aggregationIndex][group].value()
                                    / counts[aggregationIndex][group];
                        }
                    }
                    output.add(new Series(resultName, DoubleColumn.nullable(values, nulls)));
                }
                case POPULATION_VARIANCE, SAMPLE_VARIANCE, POPULATION_STANDARD_DEVIATION, SAMPLE_STANDARD_DEVIATION -> {
                    boolean sample = descriptor.kind() == Aggregation.Kind.SAMPLE_VARIANCE
                            || descriptor.kind() == Aggregation.Kind.SAMPLE_STANDARD_DEVIATION;
                    boolean standardDeviation = descriptor.kind() == Aggregation.Kind.POPULATION_STANDARD_DEVIATION
                            || descriptor.kind() == Aggregation.Kind.SAMPLE_STANDARD_DEVIATION;
                    var cache = sample ? sampleVariances : populationVariances;
                    DataFrame variance = cache.computeIfAbsent(descriptor.column(),
                            column -> groupedVariance(column, sample));
                    DataFrame result = standardDeviation
                            ? standardDeviationFromVariance(variance, descriptor.column(), sample) : variance;
                    output.add(result.column(resultName));
                }
                case MEDIAN -> output.add(median(descriptor.column()).column(resultName));
                case QUANTILE -> output.add(quantile(descriptor.column(), descriptor.probability()).column(resultName));
            }
        }
        return DataFrame.of(output.toArray(Series[]::new));
    }

    private static Series extremaSeries(String name, DataType type, Object[] selected) {
        BitSet nulls = new BitSet(selected.length);
        for (int i = 0; i < selected.length; i++) if (selected[i] == null) nulls.set(i);
        if (type == DataType.INT64) {
            long[] values = new long[selected.length];
            for (int i = 0; i < values.length; i++) if (selected[i] != null) values[i] = (Long) selected[i];
            return new Series(name, LongColumn.nullable(values, nulls));
        }
        if (type == DataType.FLOAT64) {
            double[] values = new double[selected.length];
            for (int i = 0; i < values.length; i++) if (selected[i] != null) values[i] = (Double) selected[i];
            return new Series(name, DoubleColumn.nullable(values, nulls));
        }
        java.math.BigDecimal[] values = new java.math.BigDecimal[selected.length];
        for (int i = 0; i < values.length; i++) values[i] = (java.math.BigDecimal) selected[i];
        return new Series(name, DecimalColumn.nullable(values));
    }

    private static double decimalMean(java.math.BigDecimal sum, long count) {
        return sum.divide(java.math.BigDecimal.valueOf(count),
                java.math.MathContext.DECIMAL128).doubleValue();
    }

    private static BitSet emptyResultMask(long[] counts) {
        BitSet nulls = new BitSet(counts.length);
        for (int group = 0; group < counts.length; group++)
            if (counts[group] == 0) nulls.set(group);
        return nulls;
    }

    /** Computes the median independently for each group. */
    public DataFrame median(String column) {
        return quantile(column, 0.5, column + "_median");
    }

    private DataFrame result(Series aggregate) {
        List<Series> output = groupedKeys();
        output.add(aggregate);
        return DataFrame.of(output.toArray(Series[]::new));
    }

    private List<Group> buildGroups() {
        Map<List<Object>, Group> ordered = new LinkedHashMap<>();
        for (int row = 0; row < source.rowCount(); row++) {
            List<Object> stableKey = RowKey.of(source, keyColumns, row);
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
        int[] selection() {
            return java.util.Arrays.copyOf(rows, size);
        }
    }
}
