package tech.kayys.aljabr.linalg;

/**
 * Relative residual for one least-squares right-hand side.
 *
 * @param residualNorm Euclidean norm of the residual
 * @param rightHandSideNorm Euclidean norm of the original right-hand side
 * @param normalizationDenominator denominator actually used
 * @param normalizedResidualNorm residualNorm / normalizationDenominator; positive infinity
 *        when both the denominator and residual are zero/non-zero respectively
 * @param denominatorFloorApplied whether an explicit caller-supplied floor was used
 */
public record NormalizedResidual(
        double residualNorm,
        double rightHandSideNorm,
        double normalizationDenominator,
        double normalizedResidualNorm,
        boolean denominatorFloorApplied) {

    public NormalizedResidual {
        if (!Double.isFinite(residualNorm) || residualNorm < 0.0)
            throw new IllegalArgumentException("residualNorm must be finite and non-negative");
        if (!Double.isFinite(rightHandSideNorm) || rightHandSideNorm < 0.0)
            throw new IllegalArgumentException("rightHandSideNorm must be finite and non-negative");
        if (!Double.isFinite(normalizationDenominator) || normalizationDenominator < 0.0)
            throw new IllegalArgumentException("normalizationDenominator must be finite and non-negative");
        if (Double.isNaN(normalizedResidualNorm) || normalizedResidualNorm < 0.0)
            throw new IllegalArgumentException("normalizedResidualNorm must be non-negative and not NaN");
        if (normalizationDenominator < rightHandSideNorm)
            throw new IllegalArgumentException("normalization denominator cannot be below RHS norm");
    }

    public boolean isFinite() {
        return Double.isFinite(normalizedResidualNorm);
    }
}
