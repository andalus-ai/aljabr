package tech.kayys.aljabr.ml.decomposition;

/**
 * Numerical diagnostics for a fitted PCA model.
 *
 * @param numericalRank number of singular directions retained by the rank tolerance
 * @param rankThreshold absolute singular-value cutoff used for numerical rank
 * @param conditionNumber spectral condition number; infinite when rank deficient
 * @param effectiveConditionNumber condition estimate over retained directions;
 *        infinite when numerical rank is zero
 * @param retainedComponentCount number of principal components exposed by the model
 * @param rankDeficient whether the centered/preprocessed observation matrix is rank deficient
 */
public record PrincipalComponentAnalysisDiagnostics(
        int numericalRank,
        double rankThreshold,
        double conditionNumber,
        double effectiveConditionNumber,
        int retainedComponentCount,
        boolean rankDeficient) {

    public PrincipalComponentAnalysisDiagnostics {
        if (numericalRank < 0 || retainedComponentCount < 1) {
            throw new IllegalArgumentException("ranks and retained component count must be valid");
        }
        if (!Double.isFinite(rankThreshold) || rankThreshold < 0.0) {
            throw new IllegalArgumentException("rankThreshold must be finite and non-negative");
        }
        if (Double.isNaN(conditionNumber) || conditionNumber < 0.0
                || Double.isNaN(effectiveConditionNumber) || effectiveConditionNumber < 0.0) {
            throw new IllegalArgumentException("condition estimates must be non-negative and not NaN");
        }
    }
}
