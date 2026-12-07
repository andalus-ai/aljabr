package tech.kayys.aljabr.ml.decomposition;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.statistics.OnlineMultivariateStatistics;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Single-writer streaming PCA trainer backed by mergeable online covariance.
 *
 * <p>Observations are consumed immediately; the original data is not retained.
 * For parallel ingestion, create one instance per worker and merge the
 * completed accumulators. Call {@link #fit(int)} to obtain the same immutable
 * transform model contract returned by batch {@link PrincipalComponentAnalysis}.</p>
 *
 * <p>This implementation diagonalizes the accumulated covariance matrix. Unlike
 * batch PCA, which applies SVD directly to the centered observations, covariance
 * formation squares the spectral condition number. Very small singular directions
 * can therefore be lost earlier to floating-point rounding, especially for
 * near-degenerate or nearly rank-deficient data. Use batch PCA when resolving the
 * weakest directions is more important than bounded observation storage. An
 * explicit {@link Tolerance} controls the rank cutoff; it cannot recover spectral
 * information already lost while forming covariance.</p>
 *
 * <p>Instances are not thread-safe. Parallel merge order can also produce small
 * floating-point differences; it is not a bitwise reproducibility guarantee.</p>
 */
public final class StreamingPrincipalComponentAnalysis {
    private final OnlineMultivariateStatistics statistics;

    /** Creates a trainer for a fixed number of input features. */
    public StreamingPrincipalComponentAnalysis(int featureCount) {
        this.statistics = new OnlineMultivariateStatistics(featureCount);
    }

    /** Adds one observation and returns this trainer. */
    public StreamingPrincipalComponentAnalysis add(double[] observation) {
        statistics.add(observation);
        return this;
    }

    /** Adds observations in encounter order. */
    public StreamingPrincipalComponentAnalysis addAll(double[][] observations) {
        statistics.addAll(observations);
        return this;
    }

    /**
     * Merges another worker-local trainer. The source trainer is not modified.
     */
    public StreamingPrincipalComponentAnalysis merge(StreamingPrincipalComponentAnalysis other) {
        Objects.requireNonNull(other, "other");
        statistics.merge(other.statistics);
        return this;
    }

    /** Number of observations consumed. */
    public long count() {
        return statistics.count();
    }

    /** Number of input features. */
    public int featureCount() {
        return statistics.dimension();
    }

    /**
     * Fits the smallest leading component set reaching the cumulative explained-variance target.
     * The covariance eigensystem is computed once and the observation stream is not retained.
     */
    public PrincipalComponentAnalysis fitForExplainedVariance(double targetVariance) {
        return fitForExplainedVariance(targetVariance, PrincipalComponentAnalysisOptions.defaults());
    }

    /** Fits variance-selected streaming PCA with an explicit rank tolerance. */
    public PrincipalComponentAnalysis fitForExplainedVariance(double targetVariance, Tolerance tolerance) {
        return fitForExplainedVariance(targetVariance, PrincipalComponentAnalysisOptions.defaults(), tolerance);
    }

    /** Fits variance-selected streaming PCA with explicit preprocessing options. */
    public PrincipalComponentAnalysis fitForExplainedVariance(
            double targetVariance, PrincipalComponentAnalysisOptions options) {
        return fitForExplainedVariance(targetVariance, options,
                NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    /** Fits variance-selected streaming PCA with explicit preprocessing and rank tolerance. */
    public PrincipalComponentAnalysis fitForExplainedVariance(
            double targetVariance, PrincipalComponentAnalysisOptions options, Tolerance tolerance) {
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(tolerance, "tolerance");
        PrincipalComponentAnalysis.validateVarianceTarget(targetVariance);
        if (statistics.count() < 2) {
            throw new IllegalStateException("streaming PCA requires at least two observations");
        }
        int maximumComponents = (int) Math.min(statistics.count(), statistics.dimension());
        PrincipalComponentAnalysis full = fit(maximumComponents, options, tolerance);
        return full.retainComponents(full.componentCountForExplainedVariance(targetVariance));
    }

    /**
     * Fits a PCA transform from the accumulated sample covariance.
     *
     * @param componentCount number of leading principal components to retain
     * @return immutable PCA model supporting transform and inverseTransform
     * @throws IllegalStateException if fewer than two observations were added
     */
    public PrincipalComponentAnalysis fit(int componentCount) {
        return fit(componentCount, PrincipalComponentAnalysisOptions.defaults());
    }

    /** Fits streaming PCA with an explicit rank tolerance. */
    public PrincipalComponentAnalysis fit(int componentCount, Tolerance tolerance) {
        return fit(componentCount, PrincipalComponentAnalysisOptions.defaults(), tolerance);
    }

    /**
     * Fits a PCA transform with the same preprocessing semantics as batch PCA.
     */
    public PrincipalComponentAnalysis fit(int componentCount, PrincipalComponentAnalysisOptions options) {
        return fit(componentCount, options,
                NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    /** Fits streaming PCA with explicit preprocessing options and rank tolerance. */
    public PrincipalComponentAnalysis fit(
            int componentCount, PrincipalComponentAnalysisOptions options, Tolerance tolerance) {
        Objects.requireNonNull(options, "options");
        Objects.requireNonNull(tolerance, "tolerance");
        if (statistics.count() < 2) {
            throw new IllegalStateException("streaming PCA requires at least two observations");
        }
        PrincipalComponentAnalysis.validateComponentCount(
                statistics.count(), statistics.dimension(), componentCount);
        return PrincipalComponentAnalysis.fitFromCovariance(
                Vector.of(statistics.mean()),
                statistics.covariance(),
                statistics.count(),
                componentCount,
                options,
                tolerance);
    }
}
