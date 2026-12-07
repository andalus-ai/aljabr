package tech.kayys.aljabr.dataframe;

import java.util.Arrays;
import java.util.Objects;
import java.util.Optional;

/** Package-private order-statistic kernels shared by Series quantile operations. */
final class SeriesQuantiles {
    private SeriesQuantiles() {}

    static Optional<Number> quantile(Series series, double probability) {
        Objects.requireNonNull(series, "series");
        if (!Double.isFinite(probability) || probability < 0.0 || probability > 1.0)
            throw new IllegalArgumentException("Quantile probability must be finite and in [0, 1]");
        if (series.dataType() == DataType.INT64) return integerQuantile(series, probability);
        if (series.dataType() == DataType.FLOAT64) return floatingQuantile(series, probability);
        throw new IllegalArgumentException("Quantiles require INT64 or FLOAT64: " + series.name());
    }

    private static Optional<Number> integerQuantile(Series series, double probability) {
        long[] sorted = new long[(int) series.count()];
        int size = 0;
        for (int i = 0; i < series.size(); i++)
            if (!series.isNull(i)) sorted[size++] = (Long) series.get(i);
        if (size == 0) return Optional.empty();
        Arrays.sort(sorted);
        double position = probability * (size - 1);
        int lowerIndex = (int) position;
        int upperIndex = Math.min(lowerIndex + 1, size - 1);
        double fraction = position - lowerIndex;
        long lower = sorted[lowerIndex], upper = sorted[upperIndex];
        if (fraction == 0.0 || lower == upper) return Optional.of(Long.valueOf(lower));
        return Optional.of(Double.valueOf(lower * (1.0 - fraction) + upper * fraction));
    }

    private static Optional<Number> floatingQuantile(Series series, double probability) {
        double[] sorted = new double[(int) series.count()];
        int size = 0;
        for (int i = 0; i < series.size(); i++)
            if (!series.isNull(i)) sorted[size++] = (Double) series.get(i);
        if (size == 0) return Optional.empty();
        Arrays.sort(sorted);
        double position = probability * (size - 1);
        int lowerIndex = (int) position;
        int upperIndex = Math.min(lowerIndex + 1, size - 1);
        double fraction = position - lowerIndex;
        double lower = sorted[lowerIndex], upper = sorted[upperIndex];
        if (fraction == 0.0 || lower == upper) return Optional.of(Double.valueOf(lower));
        return Optional.of(Double.valueOf(lower * (1.0 - fraction) + upper * fraction));
    }
}
