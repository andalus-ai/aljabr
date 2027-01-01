package tech.kayys.aljabr.dataframe;

import java.util.Optional;
import java.util.OptionalDouble;
import tech.kayys.aljabr.numerics.CompensatedSum;
import tech.kayys.aljabr.numerics.NonFinitePolicy;

/**
 * Descriptive statistics for one numeric Series.
 *
 * <p>Nulls are excluded. INT64 sums retain exact integer representation and
 * use checked overflow; DECIMAL sums retain exact BigDecimal representation;
 * FLOAT64 sums use compensated accumulation. Means and variances are reported
 * as double precision approximations. Variance
 * is computed in a second pass around the calculated mean with compensated
 * squared-deviation accumulation, and is reported as population and sample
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
        if (series.dataType() != DataType.INT64 && series.dataType() != DataType.FLOAT64
                && series.dataType() != DataType.DECIMAL)
            throw new IllegalArgumentException("Descriptive numeric statistics require INT64, FLOAT64, or DECIMAL: " + series.name());

        long count = 0;
        long integerSum = 0;
        java.math.BigDecimal decimalSum = java.math.BigDecimal.ZERO;
        CompensatedSum floatingSum = new CompensatedSum(NonFinitePolicy.ALLOW);
        Object minimum = null, maximum = null;
        double runningMean = 0.0;

        for (int i = 0; i < series.size(); i++) {
            if (series.isNull(i)) continue;
            Object value = series.get(i);
            double numeric = ((Number) value).doubleValue();
            count++;

            if (series.dataType() == DataType.INT64) integerSum = Math.addExact(integerSum, (Long) value);
            else if (series.dataType() == DataType.DECIMAL) decimalSum = decimalSum.add((java.math.BigDecimal) value);
            else floatingSum.add(numeric);

            if (minimum == null || compare(value, minimum, series.dataType()) < 0) minimum = value;
            if (maximum == null || compare(value, maximum, series.dataType()) > 0) maximum = value;

            double delta = numeric - runningMean;
            runningMean += delta / count;
        }

        long nullCount = series.size() - count;
        if (count == 0) {
            return new SeriesStatistics(0, nullCount, Optional.empty(), OptionalDouble.empty(),
                    Optional.empty(), Optional.empty(), OptionalDouble.empty(), OptionalDouble.empty());
        }

        Number sum;
        if (series.dataType() == DataType.INT64) sum = Long.valueOf(integerSum);
        else if (series.dataType() == DataType.DECIMAL) sum = decimalSum;
        else sum = Double.valueOf(floatingSum.value());
        double mean = series.dataType() == DataType.FLOAT64
                ? floatingSum.value() / count
                : series.dataType() == DataType.DECIMAL
                    ? decimalSum.divide(java.math.BigDecimal.valueOf(count), java.math.MathContext.DECIMAL128).doubleValue()
                    : runningMean;
        // A centered second pass avoids the large-offset cancellation that can
        // affect the one-pass Welford update for either numeric representation.
        OptionalDouble population;
        OptionalDouble sample;
        if (series.dataType() == DataType.DECIMAL) {
            // Keep the centering operation exact: converting a large decimal
            // mean to double before subtraction can erase a small spread.
            java.math.BigDecimal scaledSquaredDeviations = java.math.BigDecimal.ZERO;
            java.math.BigDecimal decimalCount = java.math.BigDecimal.valueOf(count);
            for (int i = 0; i < series.size(); i++) {
                if (series.isNull(i)) continue;
                java.math.BigDecimal scaledDelta = ((java.math.BigDecimal) series.get(i))
                        .multiply(decimalCount).subtract(decimalSum);
                scaledSquaredDeviations = scaledSquaredDeviations.add(scaledDelta.multiply(scaledDelta));
            }
            java.math.BigDecimal populationDenominator = decimalCount.pow(3);
            population = OptionalDouble.of(scaledSquaredDeviations.divide(
                    populationDenominator, java.math.MathContext.DECIMAL128).doubleValue());
            sample = count > 1
                    ? OptionalDouble.of(scaledSquaredDeviations.divide(
                            decimalCount.pow(2).multiply(java.math.BigDecimal.valueOf(count - 1)),
                            java.math.MathContext.DECIMAL128).doubleValue())
                    : OptionalDouble.empty();
        } else if (series.dataType() == DataType.INT64) {
            // Keep centering exact for INT64 too. Converting values near the
            // long limits to double before subtraction can erase small spreads.
            java.math.BigInteger integerCount = java.math.BigInteger.valueOf(count);
            java.math.BigInteger integerSumValue = java.math.BigInteger.valueOf(integerSum);
            java.math.BigInteger scaledSquaredDeviations = java.math.BigInteger.ZERO;
            for (int i = 0; i < series.size(); i++) {
                if (series.isNull(i)) continue;
                java.math.BigInteger scaledDelta = java.math.BigInteger.valueOf((Long) series.get(i))
                        .multiply(integerCount).subtract(integerSumValue);
                scaledSquaredDeviations = scaledSquaredDeviations.add(scaledDelta.multiply(scaledDelta));
            }
            java.math.BigInteger populationDenominator = integerCount.pow(3);
            population = OptionalDouble.of(new java.math.BigDecimal(scaledSquaredDeviations)
                    .divide(new java.math.BigDecimal(populationDenominator),
                            java.math.MathContext.DECIMAL128).doubleValue());
            sample = count > 1
                    ? OptionalDouble.of(new java.math.BigDecimal(scaledSquaredDeviations)
                            .divide(new java.math.BigDecimal(integerCount.pow(2)
                                            .multiply(java.math.BigInteger.valueOf(count - 1))),
                                    java.math.MathContext.DECIMAL128).doubleValue())
                    : OptionalDouble.empty();
        } else {
            CompensatedSum centeredSquares = new CompensatedSum(NonFinitePolicy.ALLOW);
            for (int i = 0; i < series.size(); i++) {
                if (series.isNull(i)) continue;
                double delta = ((Number) series.get(i)).doubleValue() - mean;
                centeredSquares.add(delta * delta);
            }
            double varianceNumerator = centeredSquares.value();
            population = OptionalDouble.of(varianceNumerator / count);
            sample = count > 1
                    ? OptionalDouble.of(varianceNumerator / (count - 1))
                    : OptionalDouble.empty();
        }
        return new SeriesStatistics(count, nullCount, Optional.of(sum), OptionalDouble.of(mean),
                Optional.of(minimum), Optional.of(maximum), population, sample);
    }

    /** Population standard deviation, derived from the population variance. */
    public OptionalDouble populationStandardDeviation() {
        return populationVariance.isPresent()
                ? OptionalDouble.of(Math.sqrt(populationVariance.getAsDouble()))
                : OptionalDouble.empty();
    }

    /** Sample standard deviation, derived from the sample variance. */
    public OptionalDouble sampleStandardDeviation() {
        return sampleVariance.isPresent()
                ? OptionalDouble.of(Math.sqrt(sampleVariance.getAsDouble()))
                : OptionalDouble.empty();
    }

    private static int compare(Object left, Object right, DataType type) {
        return switch (type) {
            case INT64 -> Long.compare((Long) left, (Long) right);
            case FLOAT64 -> Double.compare((Double) left, (Double) right);
            case DECIMAL -> ((java.math.BigDecimal) left).compareTo((java.math.BigDecimal) right);
            default -> throw new IllegalArgumentException("Unsupported numeric type: " + type);
        };
    }
}
