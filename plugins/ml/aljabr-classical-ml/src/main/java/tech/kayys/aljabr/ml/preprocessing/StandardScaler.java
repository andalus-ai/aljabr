package tech.kayys.aljabr.ml.preprocessing;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.CompensatedSum;

/**
 * Standardizes features by removing the mean and scaling to unit variance,
 * matching scikit-learn's {@code StandardScaler} (population standard deviation).
 *
 * <p>Rows are observations and columns are features. Constant columns receive
 * a scale of {@code 1.0} so transformation leaves them centered at zero without
 * dividing by zero. Accumulation uses {@link CompensatedSum} from
 * {@code aljabr-numerics}.</p>
 */
public final class StandardScaler {
    private final Vector means;
    private final Vector scales;
    private final int featureCount;

    private StandardScaler(Vector means, Vector scales) {
        this.means = means;
        this.scales = scales;
        this.featureCount = means.size();
    }

    /** Fits per-column means and population standard deviations. */
    public static StandardScaler fit(Matrix features) {
        Objects.requireNonNull(features, "features");
        int rows = features.rows();
        int cols = features.columns();
        if (rows == 0 || cols == 0) {
            throw new IllegalArgumentException("features must contain observations and columns");
        }

        double[] means = new double[cols];
        double[] scales = new double[cols];
        for (int col = 0; col < cols; col++) {
            CompensatedSum sum = new CompensatedSum();
            for (int row = 0; row < rows; row++) {
                double value = features.get(row, col);
                if (!Double.isFinite(value)) {
                    throw new IllegalArgumentException(
                            "feature value must be finite at (" + row + ", " + col + ")");
                }
                sum.add(value);
            }
            double mean = sum.value() / rows;
            means[col] = mean;

            CompensatedSum sqDiff = new CompensatedSum();
            for (int row = 0; row < rows; row++) {
                double diff = features.get(row, col) - mean;
                sqDiff.add(diff * diff);
            }
            double std = Math.sqrt(sqDiff.value() / rows);
            scales[col] = std == 0.0 ? 1.0 : std;
        }
        return new StandardScaler(Vector.of(means), Vector.of(scales));
    }

    /** Fits this scaler on {@code features} and returns the standardized copy. */
    public static FitTransformResult fitTransform(Matrix features) {
        StandardScaler scaler = fit(features);
        return new FitTransformResult(scaler, scaler.transform(features));
    }

    /** Applies {@code (x - mean) / scale} column-wise. */
    public Matrix transform(Matrix features) {
        validateFeatures(features);
        int rows = features.rows();
        double[][] out = new double[rows][featureCount];
        for (int row = 0; row < rows; row++) {
            for (int col = 0; col < featureCount; col++) {
                out[row][col] = (features.get(row, col) - means.get(col)) / scales.get(col);
            }
        }
        return Matrix.of(out);
    }

    /** Reconstructs the original feature scale via {@code z * scale + mean}. */
    public Matrix inverseTransform(Matrix standardized) {
        validateFeatures(standardized);
        int rows = standardized.rows();
        double[][] out = new double[rows][featureCount];
        for (int row = 0; row < rows; row++) {
            for (int col = 0; col < featureCount; col++) {
                out[row][col] = Math.fma(standardized.get(row, col), scales.get(col), means.get(col));
            }
        }
        return Matrix.of(out);
    }

    public Vector means() {
        return means;
    }

    public Vector scales() {
        return scales;
    }

    public int featureCount() {
        return featureCount;
    }

    private void validateFeatures(Matrix features) {
        Objects.requireNonNull(features, "features");
        if (features.columns() != featureCount) {
            throw new IllegalArgumentException(
                    "expected " + featureCount + " feature columns, got " + features.columns());
        }
    }

    /** Result of {@link #fitTransform(Matrix)}. */
    public record FitTransformResult(StandardScaler scaler, Matrix transformed) {}
}
