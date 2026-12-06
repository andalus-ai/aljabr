package tech.kayys.aljabr.linalg;

/**
 * Immutable numerical diagnostics for assessing a candidate LU solution.
 *
 * @param normwiseBackwardError normwise backward error of the candidate
 * @param componentwiseBackwardError maximum componentwise backward error
 * @param estimatedConditionNumber1 estimated matrix 1-norm condition number
 * @param pivotGrowthFactor element growth factor of the LU elimination
 * @param conditionAmplifiedBackwardError estimated condition number multiplied
 *        by normwise backward error; a scale indicator, not a certified bound
 */
public record LUSolveQuality(
        double normwiseBackwardError,
        double componentwiseBackwardError,
        double estimatedConditionNumber1,
        double pivotGrowthFactor,
        double conditionAmplifiedBackwardError) {
    public LUSolveQuality {
        requireNonNegative(normwiseBackwardError, "normwiseBackwardError");
        requireNonNegative(componentwiseBackwardError, "componentwiseBackwardError");
        requireNonNegative(estimatedConditionNumber1, "estimatedConditionNumber1");
        requireNonNegative(pivotGrowthFactor, "pivotGrowthFactor");
        requireNonNegative(conditionAmplifiedBackwardError, "conditionAmplifiedBackwardError");
    }

    private static void requireNonNegative(double value, String name) {
        if (Double.isNaN(value) || value < 0.0)
            throw new IllegalArgumentException(name + " must be non-negative");
    }
}
