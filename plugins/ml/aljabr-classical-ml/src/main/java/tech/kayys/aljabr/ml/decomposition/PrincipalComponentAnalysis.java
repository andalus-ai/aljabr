package tech.kayys.aljabr.ml.decomposition;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.SingularValueDecomposition;
import tech.kayys.aljabr.linalg.SymmetricEigenDecomposition;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Fitted principal component analysis using Aljabr's canonical decompositions.
 * Rows are observations and columns are features. Component signs are arbitrary.
 */
public final class PrincipalComponentAnalysis {
    private final Vector mean;
    private final Matrix components;
    private final double[] singularValues;
    private final double[] explainedVarianceRatios;
    private final double[] featureScales;
    private final double[] whiteningScales;
    private final PrincipalComponentAnalysisDiagnostics diagnostics;
    private final int featureCount;

    private PrincipalComponentAnalysis(Vector mean, Matrix components, double[] singularValues,
            double[] explainedVarianceRatios, double[] featureScales, double[] whiteningScales,
            PrincipalComponentAnalysisDiagnostics diagnostics, int featureCount) {
        this.mean = mean;
        this.components = components;
        this.singularValues = singularValues.clone();
        this.explainedVarianceRatios = explainedVarianceRatios.clone();
        this.featureScales = featureScales.clone();
        this.whiteningScales = whiteningScales.clone();
        this.diagnostics = Objects.requireNonNull(diagnostics, "diagnostics");
        this.featureCount = featureCount;
    }

    /** Fits centered-only PCA, preserving the historical behavior. */
    public static PrincipalComponentAnalysis fit(Matrix observations, int componentCount) {
        return fit(observations, componentCount, PrincipalComponentAnalysisOptions.defaults());
    }

    /** Fits PCA with explicit preprocessing options. */
    public static PrincipalComponentAnalysis fit(Matrix observations, int componentCount,
            PrincipalComponentAnalysisOptions options) {
        return fitInternal(observations, componentCount, options, null);
    }

    /** Fits centered-only PCA with an explicit decomposition tolerance. */
    public static PrincipalComponentAnalysis fit(Matrix observations, int componentCount, Tolerance tolerance) {
        Objects.requireNonNull(tolerance, "tolerance");
        return fitInternal(observations, componentCount, PrincipalComponentAnalysisOptions.defaults(), tolerance);
    }

    /** Fits PCA with preprocessing options and an explicit decomposition tolerance. */
    public static PrincipalComponentAnalysis fit(Matrix observations, int componentCount,
            PrincipalComponentAnalysisOptions options, Tolerance tolerance) {
        Objects.requireNonNull(tolerance, "tolerance");
        return fitInternal(observations, componentCount, options, tolerance);
    }

    private static PrincipalComponentAnalysis fitInternal(Matrix observations, int componentCount,
            PrincipalComponentAnalysisOptions options, Tolerance tolerance) {
        Objects.requireNonNull(observations, "observations");
        Objects.requireNonNull(options, "options");
        int samples = observations.rows();
        int features = observations.columns();
        int maximumComponents = Math.min(samples, features);
        if (samples < 2) throw new IllegalArgumentException("PCA requires at least two observations");
        if (componentCount < 1 || componentCount > maximumComponents) {
            throw new IllegalArgumentException("componentCount must be between 1 and " + maximumComponents);
        }

        double[] means = columnMeans(observations);
        Matrix centered = center(observations, means);
        double[] scales = options.standardize() ? sampleScales(centered) : ones(features);
        Matrix prepared = scaleColumns(centered, scales);
        SingularValueDecomposition svd = tolerance == null
                ? SingularValueDecomposition.factor(prepared)
                : SingularValueDecomposition.factor(prepared, tolerance);
        double[] allSingular = svd.singularValues();
        double[] selected = new double[componentCount];
        System.arraycopy(allSingular, 0, selected, 0, componentCount);
        double[] ratios = explainedVarianceRatios(allSingular, componentCount);
        double[][] directions = new double[features][componentCount];
        for (int i = 0; i < features; i++) {
            for (int j = 0; j < componentCount; j++) directions[i][j] = svd.v().get(i, j);
        }
        double[] whitening = whiteningScales(selected, samples, options.whiten());
        PrincipalComponentAnalysisDiagnostics diagnostics = diagnostics(
                allSingular, svd.rankThreshold(), Math.min(samples, features), componentCount);
        return new PrincipalComponentAnalysis(Vector.of(means), Matrix.of(directions),
                selected, ratios, scales, whitening, diagnostics, features);
    }

    /** Builds a fitted model from sample covariance without retaining observations. */
    static PrincipalComponentAnalysis fitFromCovariance(Vector mean, Matrix covariance,
            long sampleCount, int componentCount, PrincipalComponentAnalysisOptions options) {
        Objects.requireNonNull(mean, "mean");
        Objects.requireNonNull(covariance, "covariance");
        Objects.requireNonNull(options, "options");
        if (sampleCount < 2) throw new IllegalArgumentException("PCA requires at least two observations");
        int features = covariance.rows();
        if (covariance.columns() != features || mean.size() != features) {
            throw new IllegalArgumentException("mean and covariance dimensions must agree");
        }
        if (componentCount < 1 || componentCount > features) {
            throw new IllegalArgumentException("componentCount must be between 1 and " + features);
        }

        double[] scales = ones(features);
        if (options.standardize()) {
            for (int i = 0; i < features; i++) {
                double variance = covariance.get(i, i);
                if (variance < 0.0 && variance > -Math.ulp(Math.abs(variance)) * 16.0) variance = 0.0;
                if (variance < 0.0 || !Double.isFinite(variance)) {
                    throw new ArithmeticException("invalid covariance diagonal at feature " + i);
                }
                if (variance > 0.0) scales[i] = Math.sqrt(variance);
            }
        }
        double[][] normalized = new double[features][features];
        for (int i = 0; i < features; i++) {
            for (int j = 0; j < features; j++) {
                normalized[i][j] = covariance.get(i, j) / scales[i] / scales[j];
            }
        }
        Matrix preparedCovariance = Matrix.of(normalized);
        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(preparedCovariance);
        double[] eigenvalues = eigen.eigenvalues();
        double maximumMagnitude = 0.0;
        for (double value : eigenvalues) maximumMagnitude = Math.max(maximumMagnitude, Math.abs(value));
        double negativeRoundoff = maximumMagnitude == 0.0 ? 0.0
                : Math.ulp(maximumMagnitude) * Math.max(16.0, features * 16.0);
        for (int i = 0; i < eigenvalues.length; i++) {
            if (eigenvalues[i] < -negativeRoundoff) {
                throw new ArithmeticException("covariance matrix is not positive semidefinite");
            }
            if (eigenvalues[i] < 0.0) eigenvalues[i] = 0.0;
        }
        double maximum = 0.0;
        for (double value : eigenvalues) maximum = Math.max(maximum, value);
        double total = 0.0;
        if (maximum > 0.0) for (double value : eigenvalues) total += value / maximum;

        double[] allSingular = new double[features];
        for (int i = 0; i < features; i++) {
            allSingular[i] = Math.sqrt(eigenvalues[i]) * Math.sqrt(sampleCount - 1.0);
            if (!Double.isFinite(allSingular[i])) {
                throw new ArithmeticException("PCA singular value exceeds the finite double range");
            }
        }
        double[] selected = new double[componentCount];
        double[] ratios = new double[componentCount];
        double[][] directions = new double[features][componentCount];
        for (int component = 0; component < componentCount; component++) {
            selected[component] = allSingular[component];
            if (maximum > 0.0) ratios[component] = (eigenvalues[component] / maximum) / total;
            for (int feature = 0; feature < features; feature++) {
                directions[feature][component] = eigen.eigenvectors().get(feature, component);
            }
        }
        double rankThreshold = NumericalPrecision.FLOAT64.defaultFactorizationTolerance().relative()
                * allSingular[0];
        PrincipalComponentAnalysisDiagnostics diagnostics = diagnostics(
                allSingular, rankThreshold, (int) Math.min(sampleCount, features), componentCount);
        return new PrincipalComponentAnalysis(mean, Matrix.of(directions), selected, ratios,
                scales, whiteningScales(selected, sampleCount, options.whiten()), diagnostics, features);
    }

    /** Projects observations into retained component space. */
    public Matrix transform(Matrix observations) {
        Objects.requireNonNull(observations, "observations");
        if (observations.columns() != featureCount) {
            throw new IllegalArgumentException("observation feature count must equal " + featureCount);
        }
        Matrix projected = scaleColumns(center(observations, mean.toArray()), featureScales).multiply(components);
        if (allOne(whiteningScales)) return projected;
        double[][] values = projected.toArray();
        for (double[] row : values) for (int j = 0; j < row.length; j++) row[j] *= whiteningScales[j];
        return Matrix.of(values);
    }

    /** Reconstructs observations from component scores. */
    public Matrix inverseTransform(Matrix scores) {
        Objects.requireNonNull(scores, "scores");
        if (scores.columns() != components.columns()) {
            throw new IllegalArgumentException("score column count must equal retained component count "
                    + components.columns());
        }
        double[][] unwhitened = scores.toArray();
        for (double[] row : unwhitened) {
            for (int j = 0; j < row.length; j++) {
                row[j] = whiteningScales[j] == 0.0 ? 0.0 : row[j] / whiteningScales[j];
            }
        }
        double[][] reconstructed = Matrix.of(unwhitened).multiply(components.transpose()).toArray();
        double[] means = mean.toArray();
        for (int i = 0; i < reconstructed.length; i++) {
            for (int j = 0; j < featureCount; j++) {
                reconstructed[i][j] = reconstructed[i][j] * featureScales[j] + means[j];
            }
        }
        return Matrix.of(reconstructed);
    }

    /** Feature means used for centering. */
    public Vector mean() { return mean; }
    /** Principal directions in preprocessed feature space, shaped features-by-components. */
    public Matrix components() { return components; }
    /** Singular values corresponding to retained principal directions. */
    public double[] singularValues() { return singularValues.clone(); }
    /** Explained-variance fractions before whitening. */
    public double[] explainedVarianceRatios() { return explainedVarianceRatios.clone(); }
    /** Sum of retained explained-variance fractions. */
    public double totalExplainedVarianceRatio() {
        double total = 0.0;
        for (double ratio : explainedVarianceRatios) total += ratio;
        return total;
    }
    /** True when feature standardization was applied during fitting. */
    public boolean standardized() { return !allOne(featureScales); }
    /** True when component scores are whitened. */
    public boolean whitened() { return !allOne(whiteningScales); }
    /** Numerical rank and condition estimates for the fitted preprocessed data. */
    public PrincipalComponentAnalysisDiagnostics diagnostics() { return diagnostics; }

    private static PrincipalComponentAnalysisDiagnostics diagnostics(
            double[] spectrum, double threshold, int thinDimension, int retainedComponents) {
        int rank = 0;
        for (int i = 0; i < Math.min(spectrum.length, thinDimension); i++) {
            if (spectrum[i] > threshold) rank++;
        }
        double condition = rank == thinDimension && thinDimension > 0
                ? spectrum[thinDimension - 1] == 0.0
                        ? Double.POSITIVE_INFINITY : spectrum[0] / spectrum[thinDimension - 1]
                : Double.POSITIVE_INFINITY;
        double effective = rank == 0
                ? Double.POSITIVE_INFINITY
                : spectrum[0] / spectrum[rank - 1];
        return new PrincipalComponentAnalysisDiagnostics(rank, threshold, condition, effective,
                retainedComponents, rank < thinDimension);
    }

    private static double[] columnMeans(Matrix matrix) {
        int rows = matrix.rows(), columns = matrix.columns();
        double[] means = new double[columns];
        for (int column = 0; column < columns; column++) {
            double scale = 0.0;
            for (int row = 0; row < rows; row++) scale = Math.max(scale, Math.abs(matrix.get(row, column)));
            if (scale == 0.0) continue;
            double sum = 0.0, compensation = 0.0;
            for (int row = 0; row < rows; row++) {
                double adjusted = matrix.get(row, column) / scale - compensation;
                double next = sum + adjusted;
                compensation = (next - sum) - adjusted;
                sum = next;
            }
            means[column] = (sum / rows) * scale;
        }
        return means;
    }

    private static Matrix center(Matrix matrix, double[] means) {
        double[][] values = matrix.toArray();
        for (int i = 0; i < values.length; i++) for (int j = 0; j < means.length; j++) {
            values[i][j] -= means[j];
            if (!Double.isFinite(values[i][j])) {
                throw new ArithmeticException("centered observation is outside finite double range");
            }
        }
        return Matrix.of(values);
    }

    /** Returns divisors for sample standard deviation; constant columns use one. */
    private static double[] sampleScales(Matrix centered) {
        int rows = centered.rows(), columns = centered.columns();
        double[] scales = ones(columns);
        for (int j = 0; j < columns; j++) {
            double maximum = 0.0;
            for (int i = 0; i < rows; i++) maximum = Math.max(maximum, Math.abs(centered.get(i, j)));
            if (maximum == 0.0) continue;
            double sumSquares = 0.0;
            for (int i = 0; i < rows; i++) {
                double value = centered.get(i, j) / maximum;
                sumSquares = Math.fma(value, value, sumSquares);
            }
            double factor = Math.sqrt(sumSquares / (rows - 1.0));
            scales[j] = maximum * factor;
            if (!Double.isFinite(scales[j]) || scales[j] == 0.0) {
                throw new ArithmeticException("feature standard deviation is outside finite double range");
            }
        }
        return scales;
    }

    private static Matrix scaleColumns(Matrix matrix, double[] scales) {
        double[][] values = matrix.toArray();
        for (int i = 0; i < values.length; i++) for (int j = 0; j < scales.length; j++) {
            values[i][j] /= scales[j];
        }
        return Matrix.of(values);
    }

    private static double[] whiteningScales(double[] singular, long samples, boolean whiten) {
        double[] result = ones(singular.length);
        if (!whiten) return result;
        double numerator = Math.sqrt(samples - 1.0);
        for (int i = 0; i < singular.length; i++) {
            result[i] = singular[i] == 0.0 ? 0.0 : numerator / singular[i];
        }
        return result;
    }

    private static double[] explainedVarianceRatios(double[] singular, int retained) {
        double maximum = 0.0;
        for (double value : singular) maximum = Math.max(maximum, value);
        double[] ratios = new double[retained];
        if (maximum == 0.0) return ratios;
        double sum = 0.0;
        for (double value : singular) {
            double scaled = value / maximum;
            sum = Math.fma(scaled, scaled, sum);
        }
        for (int i = 0; i < retained; i++) {
            double scaled = singular[i] / maximum;
            ratios[i] = scaled * scaled / sum;
        }
        return ratios;
    }

    private static double[] ones(int size) {
        double[] values = new double[size];
        java.util.Arrays.fill(values, 1.0);
        return values;
    }
    private static boolean allOne(double[] values) {
        for (double value : values) if (value != 1.0) return false;
        return true;
    }
}
