package tech.kayys.aljabr.ml.preprocessing;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;

/**
 * Scales each feature linearly into a target range {@code [targetMin, targetMax]}
 * (default {@code [0, 1]}), matching scikit-learn's {@code MinMaxScaler}.
 *
 * <p>Constant columns map to {@code targetMin} without dividing by zero.</p>
 */
public final class MinMaxScaler {
    private final Vector dataMin;
    private final Vector dataMax;
    private final double targetMin;
    private final double targetMax;
    private final int featureCount;

    private MinMaxScaler(Vector dataMin, Vector dataMax, double targetMin, double targetMax) {
        this.dataMin = dataMin;
        this.dataMax = dataMax;
        this.targetMin = targetMin;
        this.targetMax = targetMax;
        this.featureCount = dataMin.size();
    }

    public static MinMaxScaler fit(Matrix features) {
        return fit(features, 0.0, 1.0);
    }

    public static MinMaxScaler fit(Matrix features, double targetMin, double targetMax) {
        Objects.requireNonNull(features, "features");
        int rows = features.rows();
        int cols = features.columns();
        if (rows == 0 || cols == 0) {
            throw new IllegalArgumentException("features must contain observations and columns");
        }
        if (!Double.isFinite(targetMin) || !Double.isFinite(targetMax) || targetMax <= targetMin) {
            throw new IllegalArgumentException("target range must be finite with targetMax > targetMin");
        }

        double[] mins = new double[cols];
        double[] maxs = new double[cols];
        for (int col = 0; col < cols; col++) {
            double min = Double.POSITIVE_INFINITY;
            double max = Double.NEGATIVE_INFINITY;
            for (int row = 0; row < rows; row++) {
                double val = features.get(row, col);
                if (!Double.isFinite(val)) {
                    throw new IllegalArgumentException(
                            "feature value must be finite at (" + row + ", " + col + ")");
                }
                if (val < min) min = val;
                if (val > max) max = val;
            }
            mins[col] = min;
            maxs[col] = max;
        }
        return new MinMaxScaler(Vector.of(mins), Vector.of(maxs), targetMin, targetMax);
    }

    public Matrix transform(Matrix features) {
        validateFeatures(features);
        int rows = features.rows();
        double span = targetMax - targetMin;
        double[][] out = new double[rows][featureCount];
        for (int col = 0; col < featureCount; col++) {
            double min = dataMin.get(col);
            double range = dataMax.get(col) - min;
            if (range == 0.0) {
                for (int row = 0; row < rows; row++) out[row][col] = targetMin;
            } else {
                double scale = span / range;
                for (int row = 0; row < rows; row++) {
                    out[row][col] = Math.fma(features.get(row, col) - min, scale, targetMin);
                }
            }
        }
        return Matrix.of(out);
    }

    public Matrix inverseTransform(Matrix scaled) {
        validateFeatures(scaled);
        int rows = scaled.rows();
        double span = targetMax - targetMin;
        double[][] out = new double[rows][featureCount];
        for (int col = 0; col < featureCount; col++) {
            double min = dataMin.get(col);
            double range = dataMax.get(col) - min;
            if (range == 0.0) {
                for (int row = 0; row < rows; row++) out[row][col] = min;
            } else {
                double invScale = range / span;
                for (int row = 0; row < rows; row++) {
                    out[row][col] = Math.fma(scaled.get(row, col) - targetMin, invScale, min);
                }
            }
        }
        return Matrix.of(out);
    }

    public Vector dataMin() {
        return dataMin;
    }

    public Vector dataMax() {
        return dataMax;
    }

    private void validateFeatures(Matrix features) {
        Objects.requireNonNull(features, "features");
        if (features.columns() != featureCount) {
            throw new IllegalArgumentException(
                    "expected " + featureCount + " feature columns, got " + features.columns());
        }
    }
}
