package tech.kayys.aljabr.ml.decomposition;

/**
 * Immutable preprocessing options for PCA.
 *
 * <p>Centering is always performed. Standardization scales each feature by
 * its sample standard deviation; constant features use a scale of one.
 * Whitening scales retained scores to unit sample variance when that variance
 * is non-zero.</p>
 */
public record PrincipalComponentAnalysisOptions(boolean standardize, boolean whiten) {
    private static final PrincipalComponentAnalysisOptions DEFAULT =
            new PrincipalComponentAnalysisOptions(false, false);

    /** Center features only, preserving the historical PCA behavior. */
    public static PrincipalComponentAnalysisOptions defaults() {
        return DEFAULT;
    }

    /** Center and scale each feature to unit sample variance. */
    public static PrincipalComponentAnalysisOptions standardized() {
        return new PrincipalComponentAnalysisOptions(true, false);
    }

    /** Center features and whiten retained component scores. */
    public static PrincipalComponentAnalysisOptions whitened() {
        return new PrincipalComponentAnalysisOptions(false, true);
    }

    /** Center, standardize features, and whiten retained component scores. */
    public static PrincipalComponentAnalysisOptions standardizedAndWhitened() {
        return new PrincipalComponentAnalysisOptions(true, true);
    }
}
