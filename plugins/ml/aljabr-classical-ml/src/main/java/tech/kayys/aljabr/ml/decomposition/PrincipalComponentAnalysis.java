package tech.kayys.aljabr.ml.decomposition;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.SingularValueDecomposition;
import tech.kayys.aljabr.linalg.SymmetricEigenDecomposition;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Fitted principal component analysis using the canonical Aljabr SVD implementation.
 *
 * <p>Rows are observations and columns are features. The model centers each
 * feature, computes a thin SVD of the centered observation matrix, and keeps
 * the requested leading right singular vectors as principal directions.
 * Features are centered but not standardized.</p>
 *
 * <p>Component signs are mathematically arbitrary. Consumers should compare
 * subspaces or absolute direction alignment rather than relying on a fixed
 * sign convention.</p>
 */
public final class PrincipalComponentAnalysis {
    private final Vector mean;
    private final Matrix components;
    private final double[] singularValues;
    private final double[] explainedVarianceRatios;
    private final int featureCount;

    private PrincipalComponentAnalysis(
            Vector mean,
            Matrix components,
            double[] singularValues,
            double[] explainedVarianceRatios,
            int featureCount) {
        this.mean = mean;
        this.components = components;
        this.singularValues = singularValues;
        this.explainedVarianceRatios = explainedVarianceRatios;
        this.featureCount = featureCount;
    }

    /** Fits PCA using the default SVD factorization tolerance. */
    public static PrincipalComponentAnalysis fit(Matrix observations, int componentCount) {
        Objects.requireNonNull(observations, "observations");
        return fitCentered(observations, componentCount, null);
    }

    /** Fits PCA using an explicit numerical rank/convergence tolerance. */
    public static PrincipalComponentAnalysis fit(
            Matrix observations, int componentCount, Tolerance tolerance) {
        Objects.requireNonNull(tolerance, "tolerance");
        return fitCentered(observations, componentCount, tolerance);
    }

    private static PrincipalComponentAnalysis fitCentered(
            Matrix observations, int componentCount, Tolerance tolerance) {
        Objects.requireNonNull(observations, "observations");
        int sampleCount = observations.rows();
        int featureCount = observations.columns();
        int maximumComponents = Math.min(sampleCount, featureCount);
        if (sampleCount < 2) {
            throw new IllegalArgumentException("PCA requires at least two observations");
        }
        if (componentCount < 1 || componentCount > maximumComponents) {
            throw new IllegalArgumentException(
                    "componentCount must be between 1 and " + maximumComponents);
        }

        double[] means = columnMeans(observations);
        Matrix centered = center(observations, means);
        SingularValueDecomposition decomposition = tolerance == null
                ? SingularValueDecomposition.factor(centered)
                : SingularValueDecomposition.factor(centered, tolerance);

        double[] allSingularValues = decomposition.singularValues();
        double[] selectedSingularValues = new double[componentCount];
        double[] ratios = explainedVarianceRatios(allSingularValues, componentCount);
        double[][] directions = new double[featureCount][componentCount];
        for (int feature = 0; feature < featureCount; feature++) {
            for (int component = 0; component < componentCount; component++) {
                directions[feature][component] = decomposition.v().get(feature, component);
            }
        }
        System.arraycopy(allSingularValues, 0, selectedSingularValues, 0, componentCount);

        return new PrincipalComponentAnalysis(
                Vector.of(means), Matrix.of(directions), selectedSingularValues, ratios, featureCount);
    }

    /**
     * Builds a PCA model from a sample covariance matrix and its observation
     * count. Package-private so streaming PCA can reuse the same fitted model
     * contract without materializing the original observations.
     */
    static PrincipalComponentAnalysis fitFromCovariance(
            Vector mean, Matrix covariance, long sampleCount, int componentCount) {
        Objects.requireNonNull(mean, "mean");
        Objects.requireNonNull(covariance, "covariance");
        if (sampleCount < 2) {
            throw new IllegalArgumentException("PCA requires at least two observations");
        }
        int features = covariance.rows();
        if (covariance.columns() != features || mean.size() != features) {
            throw new IllegalArgumentException("mean and covariance dimensions must agree");
        }
        if (componentCount < 1 || componentCount > features) {
            throw new IllegalArgumentException(
                    "componentCount must be between 1 and " + features);
        }

        SymmetricEigenDecomposition decomposition = SymmetricEigenDecomposition.factor(covariance);
        double[] eigenvalues = decomposition.eigenvalues();
        double maximumMagnitude = 0.0;
        for (double eigenvalue : eigenvalues) {
            maximumMagnitude = Math.max(maximumMagnitude, Math.abs(eigenvalue));
        }
        double negativeRoundoff = maximumMagnitude == 0.0
                ? 0.0
                : Math.ulp(maximumMagnitude) * Math.max(16.0, features * 16.0);
        for (int i = 0; i < eigenvalues.length; i++) {
            if (eigenvalues[i] < -negativeRoundoff) {
                throw new ArithmeticException("covariance matrix is not positive semidefinite");
            }
            if (eigenvalues[i] < 0.0) eigenvalues[i] = 0.0;
        }

        double maximum = 0.0;
        for (double eigenvalue : eigenvalues) maximum = Math.max(maximum, eigenvalue);
        double scaledTotal = 0.0;
        if (maximum > 0.0) {
            for (double eigenvalue : eigenvalues) {
                double scaled = eigenvalue / maximum;
                scaledTotal = Math.fma(scaled, 1.0, scaledTotal);
            }
        }

        double[] selectedSingularValues = new double[componentCount];
        double[] ratios = new double[componentCount];
        double[][] directions = new double[features][componentCount];
        double sampleScale = Math.sqrt(sampleCount - 1.0);
        for (int component = 0; component < componentCount; component++) {
            double singularValue = Math.sqrt(eigenvalues[component]) * sampleScale;
            if (!Double.isFinite(singularValue)) {
                throw new ArithmeticException("PCA singular value exceeds the finite double range");
            }
            selectedSingularValues[component] = singularValue;
            if (maximum > 0.0) {
                double scaled = eigenvalues[component] / maximum;
                ratios[component] = scaled / scaledTotal;
            }
            for (int feature = 0; feature < features; feature++) {
                directions[feature][component] =
                        decomposition.eigenvectors().get(feature, component);
            }
        }
        return new PrincipalComponentAnalysis(
                mean, Matrix.of(directions), selectedSingularValues, ratios, features);
    }

    /**
     * Projects observations into the retained principal-component space.
     *
     * @param observations rows of observations with the fitted feature count
     * @return scores with shape observations-by-components
     */
    public Matrix transform(Matrix observations) {
        Objects.requireNonNull(observations, "observations");
        if (observations.columns() != featureCount) {
            throw new IllegalArgumentException("observation feature count must equal " + featureCount);
        }
        return center(observations, mean.toArray()).multiply(components);
    }

    /**
     * Reconstructs observations from component scores.
     *
     * @param scores rows of scores with one column per retained component
     * @return reconstructed observations with the original feature count
     */
    public Matrix inverseTransform(Matrix scores) {
        Objects.requireNonNull(scores, "scores");
        if (scores.columns() != components.columns()) {
            throw new IllegalArgumentException(
                    "score column count must equal retained component count " + components.columns());
        }
        Matrix reconstructed = scores.multiply(components.transpose());
        double[][] values = reconstructed.toArray();
        double[] means = mean.toArray();
        for (int row = 0; row < values.length; row++) {
            for (int feature = 0; feature < featureCount; feature++) {
                values[row][feature] += means[feature];
            }
        }
        return Matrix.of(values);
    }

    /** Feature means used to center observations. */
    public Vector mean() {
        return mean;
    }

    /** Principal directions, shaped features-by-components. */
    public Matrix components() {
        return components;
    }

    /** Singular values corresponding to the retained principal directions. */
    public double[] singularValues() {
        return singularValues.clone();
    }

    /**
     * Fraction of total centered sum-of-squares explained by each retained
     * component. Values are zero when the complete input has zero variance.
     */
    public double[] explainedVarianceRatios() {
        return explainedVarianceRatios.clone();
    }

    /** Sum of the explained-variance ratios for all retained components. */
    public double totalExplainedVarianceRatio() {
        double total = 0.0;
        for (double ratio : explainedVarianceRatios) total += ratio;
        return total;
    }

    private static double[] columnMeans(Matrix observations) {
        int rows = observations.rows();
        int columns = observations.columns();
        double[] means = new double[columns];
        for (int column = 0; column < columns; column++) {
            double scale = 0.0;
            for (int row = 0; row < rows; row++) {
                scale = Math.max(scale, Math.abs(observations.get(row, column)));
            }
            if (scale == 0.0) continue;

            // Sum normalized values with compensation so a large finite
            // column cannot overflow merely while computing its mean.
            double sum = 0.0;
            double compensation = 0.0;
            for (int row = 0; row < rows; row++) {
                double value = observations.get(row, column) / scale;
                double adjusted = value - compensation;
                double next = sum + adjusted;
                compensation = (next - sum) - adjusted;
                sum = next;
            }
            means[column] = (sum / rows) * scale;
        }
        return means;
    }

    private static Matrix center(Matrix observations, double[] means) {
        double[][] centered = observations.toArray();
        for (int row = 0; row < observations.rows(); row++) {
            for (int column = 0; column < observations.columns(); column++) {
                centered[row][column] -= means[column];
                if (!Double.isFinite(centered[row][column])) {
                    throw new ArithmeticException(
                            "centered observation is outside the finite double range at ("
                                    + row + ", " + column + ")");
                }
            }
        }
        return Matrix.of(centered);
    }

    private static double[] explainedVarianceRatios(double[] singularValues, int componentCount) {
        double maximum = 0.0;
        for (double singularValue : singularValues) maximum = Math.max(maximum, singularValue);
        double[] ratios = new double[componentCount];
        if (maximum == 0.0) return ratios;

        double scaledSumSquares = 0.0;
        for (double singularValue : singularValues) {
            double scaled = singularValue / maximum;
            scaledSumSquares = Math.fma(scaled, scaled, scaledSumSquares);
        }
        for (int component = 0; component < componentCount; component++) {
            double scaled = singularValues[component] / maximum;
            ratios[component] = (scaled * scaled) / scaledSumSquares;
        }
        return ratios;
    }
}
