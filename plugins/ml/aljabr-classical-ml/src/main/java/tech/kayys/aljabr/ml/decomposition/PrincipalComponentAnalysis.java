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
 * Rows are observations and columns are features. Each component is oriented so its
 * largest-magnitude loading is non-negative; this resolves sign ambiguity, not
 * rotational ambiguity within a repeated or nearly repeated eigenspace.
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

    /**
     * Fits the smallest leading component set whose cumulative explained variance
     * reaches the requested fraction. The full spectrum is decomposed only once.
     *
     * @param targetVariance cumulative explained-variance target in (0, 1]
     */
    public static PrincipalComponentAnalysis fitForExplainedVariance(
            Matrix observations, double targetVariance) {
        return fitForExplainedVariance(observations, targetVariance,
                PrincipalComponentAnalysisOptions.defaults());
    }

    /** Fits variance-selected centered-only PCA with an explicit decomposition tolerance. */
    public static PrincipalComponentAnalysis fitForExplainedVariance(
            Matrix observations, double targetVariance, Tolerance tolerance) {
        Objects.requireNonNull(tolerance, "tolerance");
        return fitForExplainedVariance(observations, targetVariance,
                PrincipalComponentAnalysisOptions.defaults(), tolerance);
    }

    /** Fits variance-selected PCA with explicit preprocessing options. */
    public static PrincipalComponentAnalysis fitForExplainedVariance(
            Matrix observations, double targetVariance, PrincipalComponentAnalysisOptions options) {
        Objects.requireNonNull(observations, "observations");
        validateVarianceTarget(targetVariance);
        PrincipalComponentAnalysis full = fit(observations,
                Math.min(observations.rows(), observations.columns()), options);
        return full.retainComponents(full.componentCountForExplainedVariance(targetVariance));
    }

    /** Fits variance-selected PCA with explicit preprocessing and decomposition tolerance. */
    public static PrincipalComponentAnalysis fitForExplainedVariance(
            Matrix observations, double targetVariance, PrincipalComponentAnalysisOptions options,
            Tolerance tolerance) {
        Objects.requireNonNull(observations, "observations");
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(tolerance, "tolerance");
        validateVarianceTarget(targetVariance);
        PrincipalComponentAnalysis full = fit(observations,
                Math.min(observations.rows(), observations.columns()), options, tolerance);
        return full.retainComponents(full.componentCountForExplainedVariance(targetVariance));
    }

    private static PrincipalComponentAnalysis fitInternal(Matrix observations, int componentCount,
            PrincipalComponentAnalysisOptions options, Tolerance tolerance) {
        Objects.requireNonNull(observations, "observations");
        Objects.requireNonNull(options, "options");
        int samples = observations.rows();
        int features = observations.columns();
        if (samples < 2) throw new IllegalArgumentException("PCA requires at least two observations");
        validateComponentCount(samples, features, componentCount);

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
        canonicalizeComponentSigns(directions);
        double[] whitening = whiteningScales(selected, samples, options.whiten());
        PrincipalComponentAnalysisDiagnostics diagnostics = diagnostics(
                allSingular, svd.rankThreshold(), Math.min(samples, features), componentCount);
        return new PrincipalComponentAnalysis(Vector.of(means), Matrix.of(directions),
                selected, ratios, scales, whitening, diagnostics, features);
    }

    /** Builds a centered-only fitted model from a Frequent-Directions row sketch. */
    static PrincipalComponentAnalysis fitFromSketch(Vector mean, Matrix sketch, long sampleCount,
            int componentCount, double totalCenteredSumSquares, Tolerance tolerance) {
        Objects.requireNonNull(mean, "mean");
        Objects.requireNonNull(sketch, "sketch");
        Objects.requireNonNull(tolerance, "tolerance");
        if (sampleCount < 2) throw new IllegalArgumentException("PCA requires at least two observations");
        int features = sketch.columns();
        if (mean.size() != features) throw new IllegalArgumentException("mean and sketch dimensions must agree");
        validateComponentCount(sampleCount, features, componentCount);
        if (!Double.isFinite(totalCenteredSumSquares) || totalCenteredSumSquares < 0.0) {
            throw new IllegalArgumentException("total centered sum of squares must be finite and non-negative");
        }
        SingularValueDecomposition svd = SingularValueDecomposition.factor(sketch, tolerance);
        double[] spectrum = svd.singularValues();
        double[] selected = java.util.Arrays.copyOf(spectrum, componentCount);
        double[] ratios = new double[componentCount];
        if (totalCenteredSumSquares > 0.0) {
            for (int i = 0; i < componentCount; i++) {
                ratios[i] = (selected[i] / Math.sqrt(totalCenteredSumSquares))
                        * (selected[i] / Math.sqrt(totalCenteredSumSquares));
            }
        }
        double[][] directions = new double[features][componentCount];
        for (int row = 0; row < features; row++) {
            for (int column = 0; column < componentCount; column++) {
                directions[row][column] = svd.v().get(row, column);
            }
        }
        canonicalizeComponentSigns(directions);
        PrincipalComponentAnalysisDiagnostics diagnostics = diagnostics(
                spectrum, svd.rankThreshold(), Math.min(sketch.rows(), features), componentCount);
        return new PrincipalComponentAnalysis(mean, Matrix.of(directions), selected, ratios,
                ones(features), ones(componentCount), diagnostics, features);
    }

    /** Builds a fitted model from sample covariance without retaining observations. */
    static PrincipalComponentAnalysis fitFromCovariance(Vector mean, Matrix covariance,
            long sampleCount, int componentCount, PrincipalComponentAnalysisOptions options) {
        return fitFromCovariance(mean, covariance, sampleCount, componentCount, options,
                NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    static PrincipalComponentAnalysis fitFromCovariance(Vector mean, Matrix covariance,
            long sampleCount, int componentCount, PrincipalComponentAnalysisOptions options,
            Tolerance tolerance) {
        Objects.requireNonNull(mean, "mean");
        Objects.requireNonNull(covariance, "covariance");
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(tolerance, "tolerance");
        if (sampleCount < 2) throw new IllegalArgumentException("PCA requires at least two observations");
        int features = covariance.rows();
        if (covariance.columns() != features || mean.size() != features) {
            throw new IllegalArgumentException("mean and covariance dimensions must agree");
        }
        validateComponentCount(sampleCount, features, componentCount);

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
        // The covariance eigensolver's convergence tolerance is dimensionless
        // relative to covariance scale. The caller's absolute tolerance is
        // applied below to singular values for rank diagnostics, matching SVD.
        double convergenceRelative = Math.max(1.0e-15, tolerance.relative());
        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(
                preparedCovariance, Tolerance.relativeOnly(convergenceRelative));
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
        canonicalizeComponentSigns(directions);
        double rankThreshold = tolerance.absolute() + tolerance.relative() * allSingular[0];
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
        for (int i = 0; i < unwhitened.length; i++) {
            for (int j = 0; j < unwhitened[i].length; j++) {
                double score = unwhitened[i][j];
                if (!Double.isFinite(score)) {
                    throw new IllegalArgumentException(
                            "scores must be finite; found " + score + " at (" + i + ", " + j + ")");
                }
                unwhitened[i][j] = whiteningScales[j] == 0.0 ? 0.0 : score / whiteningScales[j];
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

    /** Cumulative explained-variance fractions for retained components (scree data). */
    public double[] cumulativeExplainedVarianceRatios() {
        double[] cumulative = new double[explainedVarianceRatios.length];
        double total = 0.0;
        for (int i = 0; i < cumulative.length; i++) {
            total += explainedVarianceRatios[i];
            cumulative[i] = Math.min(1.0, total);
        }
        return cumulative;
    }

    /** Returns the smallest retained component count meeting a cumulative variance target. */
    public int componentCountForExplainedVariance(double targetVariance) {
        validateVarianceTarget(targetVariance);
        double[] cumulative = cumulativeExplainedVarianceRatios();
        if (cumulative.length == 0 || cumulative[cumulative.length - 1] == 0.0) {
            throw new IllegalStateException("cannot select components from zero-variance data");
        }
        // Allow only a small accumulation-rounding margin; never report a
        // component count that cannot meet the requested target from this model.
        double roundingAllowance = Math.ulp(1.0) * Math.max(4, cumulative.length * 4);
        if (cumulative[cumulative.length - 1] + roundingAllowance < targetVariance) {
            throw new IllegalStateException(
                    "retained components do not reach the requested explained-variance target");
        }
        for (int i = 0; i < cumulative.length; i++) {
            if (cumulative[i] + roundingAllowance >= targetVariance) return i + 1;
        }
        return cumulative.length;
    }

    PrincipalComponentAnalysis retainComponents(int count) {
        if (count < 1 || count > components.columns()) {
            throw new IllegalArgumentException("retained component count is out of range");
        }
        if (count == components.columns()) return this;
        double[][] directions = new double[featureCount][count];
        for (int row = 0; row < featureCount; row++) {
            for (int column = 0; column < count; column++) {
                directions[row][column] = components.get(row, column);
            }
        }
        double[] retainedSingular = java.util.Arrays.copyOf(singularValues, count);
        double[] retainedRatios = java.util.Arrays.copyOf(explainedVarianceRatios, count);
        double[] retainedWhitening = java.util.Arrays.copyOf(whiteningScales, count);
        PrincipalComponentAnalysisDiagnostics retainedDiagnostics =
                new PrincipalComponentAnalysisDiagnostics(diagnostics.numericalRank(),
                        diagnostics.rankThreshold(), diagnostics.conditionNumber(),
                        diagnostics.effectiveConditionNumber(), count, diagnostics.rankDeficient());
        return new PrincipalComponentAnalysis(mean, Matrix.of(directions), retainedSingular,
                retainedRatios, featureScales, retainedWhitening, retainedDiagnostics, featureCount);
    }

    static void validateComponentCount(long samples, int features, int componentCount) {
        int maximumComponents = (int) Math.min(samples, features);
        if (componentCount < 1 || componentCount > maximumComponents) {
            throw new IllegalArgumentException("componentCount must be between 1 and " + maximumComponents);
        }
    }

    static void validateVarianceTarget(double targetVariance) {
        if (!Double.isFinite(targetVariance) || targetVariance <= 0.0 || targetVariance > 1.0) {
            throw new IllegalArgumentException("targetVariance must be finite and in (0, 1]");
        }
    }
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

    /** Applies a deterministic sign convention without changing the represented subspace. */
    private static void canonicalizeComponentSigns(double[][] directions) {
        if (directions.length == 0) return;
        int components = directions[0].length;
        for (int component = 0; component < components; component++) {
            int pivot = 0;
            double largestMagnitude = Math.abs(directions[0][component]);
            for (int feature = 1; feature < directions.length; feature++) {
                double magnitude = Math.abs(directions[feature][component]);
                if (magnitude > largestMagnitude) {
                    largestMagnitude = magnitude;
                    pivot = feature;
                }
            }
            if (directions[pivot][component] < 0.0) {
                for (double[] direction : directions) direction[component] = -direction[component];
            }
        }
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
            double observation = values[i][j];
            if (!Double.isFinite(observation)) {
                throw new IllegalArgumentException(
                        "observations must be finite; found " + observation + " at (" + i + ", " + j + ")");
            }
            values[i][j] = observation - means[j];
            if (!Double.isFinite(values[i][j])) {
                throw new ArithmeticException(
                        "centered observation is outside finite double range at (" + i + ", " + j + ")");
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
