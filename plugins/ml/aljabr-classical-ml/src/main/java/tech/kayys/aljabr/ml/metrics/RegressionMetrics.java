package tech.kayys.aljabr.ml.metrics;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.CompensatedSum;

/**
 * Common regression evaluation metrics using {@link CompensatedSum} for
 * accurate accumulation on large or ill-scaled target vectors.
 */
public final class RegressionMetrics {
    private RegressionMetrics() {}

    public static double mse(Vector actual, Vector predicted) {
        validate(actual, predicted);
        CompensatedSum sum = new CompensatedSum();
        for (int i = 0; i < actual.size(); i++) {
            double err = actual.get(i) - predicted.get(i);
            sum.add(err * err);
        }
        return sum.value() / actual.size();
    }

    public static double rmse(Vector actual, Vector predicted) {
        return Math.sqrt(mse(actual, predicted));
    }

    public static double mae(Vector actual, Vector predicted) {
        validate(actual, predicted);
        CompensatedSum sum = new CompensatedSum();
        for (int i = 0; i < actual.size(); i++) {
            sum.add(Math.abs(actual.get(i) - predicted.get(i)));
        }
        return sum.value() / actual.size();
    }

    /**
     * Coefficient of determination ({@code R^2 = 1 - SS_res / SS_tot}).
     * If all true targets are identical, returns {@code 1.0} for exact
     * predictions and {@code 0.0} otherwise.
     */
    public static double r2(Vector actual, Vector predicted) {
        validate(actual, predicted);
        int n = actual.size();
        CompensatedSum meanSum = new CompensatedSum();
        for (int i = 0; i < n; i++) meanSum.add(actual.get(i));
        double mean = meanSum.value() / n;

        CompensatedSum ssRes = new CompensatedSum();
        CompensatedSum ssTot = new CompensatedSum();
        for (int i = 0; i < n; i++) {
            double err = actual.get(i) - predicted.get(i);
            double dev = actual.get(i) - mean;
            ssRes.add(err * err);
            ssTot.add(dev * dev);
        }
        double res = ssRes.value();
        double tot = ssTot.value();
        if (tot == 0.0) {
            return res == 0.0 ? 1.0 : 0.0;
        }
        return 1.0 - res / tot;
    }

    private static void validate(Vector actual, Vector predicted) {
        Objects.requireNonNull(actual, "actual");
        Objects.requireNonNull(predicted, "predicted");
        if (actual.size() != predicted.size()) {
            throw new IllegalArgumentException("actual and predicted must have the same length");
        }
        if (actual.size() == 0) {
            throw new IllegalArgumentException("metric inputs must not be empty");
        }
        for (int i = 0; i < actual.size(); i++) {
            if (!Double.isFinite(actual.get(i)) || !Double.isFinite(predicted.get(i))) {
                throw new IllegalArgumentException("metric inputs must be finite at index " + i);
            }
        }
    }
}
