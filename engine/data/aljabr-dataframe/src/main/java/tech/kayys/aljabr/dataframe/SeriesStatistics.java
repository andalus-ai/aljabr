package tech.kayys.aljabr.dataframe;

import java.util.Optional;
import java.util.OptionalDouble;

/**
 * Descriptive statistics for one numeric Series.
 *
 * <p>Nulls are excluded. INT64 sums retain exact integer representation and
 * use checked overflow; FLOAT64 sums use compensated accumulation. Variance
 * uses a one-pass Welford accumulator and is reported as population and sample
 * variance. Sample variance is absent when fewer than two values are present.</p>
 */
public record SeriesStatistics(
        long count,
        long nullCount,
        Optional<Number> sum,
        OptionalDouble mean,
        Optional<Object> min,
        Optional<Object> max,
        OptionalDouble populationVariance,
        OptionalDouble sampleVariance) {

    public SeriesStatistics {
        if (count < 0 || nullCount < 0) throw new IllegalArgumentException("Counts must be non-negative");
        sum = java.util.Objects.requireNonNull(sum, "sum");
        mean = java.util.Objects.requireNonNull(mean, "mean");
        min = java.util.Objects.requireNonNull(min, "min");
        max = java.util.Objects.requireNonNull(max, "max");
        populationVariance = java.util.Objects.requireNonNull(populationVariance, "populationVariance");
        sampleVariance = java.util.Objects.requireNonNull(sampleVariance, "sampleVariance");
    }

    static SeriesStatistics calculate(Series series) {
        if (series.dataType() != DataType.INT64 && series.dataType() != DataType.FLOAT64)
            throw new IllegalArgumentException("Descriptive numeric statistics require INT64 or FLOAT64: " + series.name());

        long count = 0;
        long integerSum = 0;
        CompensatedSum floatingSum = new CompensatedSum();
        Object minimum = null, maximum = null;
        double runningMean = 0.0, squaredDeviations = 0.0;

        for (int i = 0; i < series.size(); i++) {
            if (series.isNull(i)) continue;
            Object value = series.get(i);
            double numeric = ((Number) value).doubleValue();
            count++;

            if (series.dataType() == DataType.INT64) integerSum = Math.addExact(integerSum, (Long) value);
            else floatingSum.add(numeric);

            if (minimum == null || compare(value, minimum, series.dataType()) < 0) minimum = value;
            if (maximum == null || compare(value, maximum, series.dataType()) > 0) maximum = value;

            double delta = numeric - runningMean;
            runningMean += delta / count;
            double deltaAfter = numeric - runningMean;
            squaredDeviations += delta * deltaAfter;
        }

        long nullCount = series.size() - count;
        if (count == 0) {
            return new SeriesStatistics(0, nullCount, Optional.empty(), OptionalDouble.empty(),
                    Optional.empty(), Optional.empty(), OptionalDouble.empty(), OptionalDouble.empty());
        }

        Number sum;
        if (series.dataType() == DataType.INT64) sum = Long.valueOf(integerSum);
        else sum = Double.valueOf(floatingSum.value());
        double mean = series.dataType() == DataType.FLOAT64
                ? floatingSum.value() / count
                : runningMean;
        double varianceNumerator = squaredDeviations;
        if (series.dataType() == DataType.FLOAT64) {
            // A second pass around the compensated mean avoids cancellation in
            // Welford's running mean for tightly clustered, large-magnitude values.
            CompensatedSum centeredSquares = new CompensatedSum();
            for (int i = 0; i < series.size(); i++) {
                if (series.isNull(i)) continue;
                double delta = ((Double) series.get(i)) - mean;
                centeredSquares.add(delta * delta);
            }
            varianceNumerator = centeredSquares.value();
        }
        OptionalDouble population = OptionalDouble.of(varianceNumerator / count);
        OptionalDouble sample = count > 1
                ? OptionalDouble.of(varianceNumerator / (count - 1))
                : OptionalDouble.empty();
        return new SeriesStatistics(count, nullCount, Optional.of(sum), OptionalDouble.of(mean),
                Optional.of(minimum), Optional.of(maximum), population, sample);
    }

    private static int compare(Object left, Object right, DataType type) {
        return switch (type) {
            case INT64 -> Long.compare((Long) left, (Long) right);
            case FLOAT64 -> Double.compare((Double) left, (Double) right);
            default -> throw new IllegalArgumentException("Unsupported numeric type: " + type);
        };
    }
}
