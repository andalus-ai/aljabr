package tech.kayys.aljabr.dataframe;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/** Package-private order-statistic kernels shared by Series quantile operations. */
final class SeriesQuantiles {
    private SeriesQuantiles() {}

    static Optional<Number> quantile(Series series, double probability) {
        return quantiles(series, probability).get(0);
    }

    static List<Optional<Number>> quantiles(Series series, double... probabilities) {
        Objects.requireNonNull(series, "series");
        Objects.requireNonNull(probabilities, "probabilities");
        for (double probability : probabilities) validateProbability(probability);
        if (series.dataType() == DataType.INT64) return integerQuantiles(series, probabilities);
        if (series.dataType() == DataType.FLOAT64) return floatingQuantiles(series, probabilities);
        if (series.dataType() == DataType.DECIMAL) return decimalQuantiles(series, probabilities);
        throw new IllegalArgumentException("Quantiles require INT64, FLOAT64, or DECIMAL: " + series.name());
    }

    private static List<Optional<Number>> integerQuantiles(Series series, double[] probabilities) {
        long[] sorted = new long[(int) series.count()];
        int size = 0;
        for (int i = 0; i < series.size(); i++)
            if (!series.isNull(i)) sorted[size++] = (Long) series.get(i);
        if (size == 0) return emptyResults(probabilities.length);
        Arrays.sort(sorted);
        List<Optional<Number>> results = new ArrayList<>(probabilities.length);
        for (double probability : probabilities) {
            double position = probability * (size - 1);
            int lowerIndex = (int) position;
            int upperIndex = Math.min(lowerIndex + 1, size - 1);
            double fraction = position - lowerIndex;
            long lower = sorted[lowerIndex], upper = sorted[upperIndex];
            if (fraction == 0.0 || lower == upper) results.add(Optional.of(Long.valueOf(lower)));
            else {
                BigDecimal lowerValue = BigDecimal.valueOf(lower);
                BigDecimal interpolated = lowerValue.add(
                        BigDecimal.valueOf(upper).subtract(lowerValue)
                                .multiply(BigDecimal.valueOf(fraction)));
                results.add(Optional.of(interpolated));
            }
        }
        return List.copyOf(results);
    }

    private static List<Optional<Number>> decimalQuantiles(Series series, double[] probabilities) {
        BigDecimal[] sorted = new BigDecimal[(int) series.count()];
        int size = 0;
        for (int i = 0; i < series.size(); i++)
            if (!series.isNull(i)) sorted[size++] = (BigDecimal) series.get(i);
        if (size == 0) return emptyResults(probabilities.length);
        Arrays.sort(sorted);
        List<Optional<Number>> results = new ArrayList<>(probabilities.length);
        for (double probability : probabilities) {
            double position = probability * (size - 1);
            int lowerIndex = (int) position;
            int upperIndex = Math.min(lowerIndex + 1, size - 1);
            double fraction = position - lowerIndex;
            BigDecimal lower = sorted[lowerIndex], upper = sorted[upperIndex];
            if (fraction == 0.0 || lower.compareTo(upper) == 0) results.add(Optional.of(lower));
            else {
                BigDecimal interpolated = lower.add(upper.subtract(lower)
                        .multiply(BigDecimal.valueOf(fraction)));
                results.add(Optional.of(interpolated));
            }
        }
        return List.copyOf(results);
    }

    private static List<Optional<Number>> floatingQuantiles(Series series, double[] probabilities) {
        double[] sorted = new double[(int) series.count()];
        int size = 0;
        for (int i = 0; i < series.size(); i++)
            if (!series.isNull(i)) sorted[size++] = (Double) series.get(i);
        if (size == 0) return emptyResults(probabilities.length);
        Arrays.sort(sorted);
        List<Optional<Number>> results = new ArrayList<>(probabilities.length);
        for (double probability : probabilities) {
            double position = probability * (size - 1);
            int lowerIndex = (int) position;
            int upperIndex = Math.min(lowerIndex + 1, size - 1);
            double fraction = position - lowerIndex;
            double lower = sorted[lowerIndex], upper = sorted[upperIndex];
            if (fraction == 0.0 || lower == upper) results.add(Optional.of(Double.valueOf(lower)));
            else results.add(Optional.of(Double.valueOf(lower * (1.0 - fraction) + upper * fraction)));
        }
        return List.copyOf(results);
    }

    private static List<Optional<Number>> emptyResults(int count) {
        return java.util.Collections.nCopies(count, Optional.empty());
    }

    private static void validateProbability(double probability) {
        if (!Double.isFinite(probability) || probability < 0.0 || probability > 1.0)
            throw new IllegalArgumentException("Quantile probability must be finite and in [0, 1]");
    }
}
