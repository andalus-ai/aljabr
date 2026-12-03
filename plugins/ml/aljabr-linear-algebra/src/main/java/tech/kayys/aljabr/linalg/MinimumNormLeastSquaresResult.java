package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Diagnostics for a Moore-Penrose minimum-norm least-squares solution.
 *
 * @param solution minimum-Euclidean-norm solution in the original variable space
 * @param residualNorm Euclidean norm of {@code A*solution - b}
 * @param rank numerical rank under the factorization tolerance
 * @param retainedConditionEstimate ratio of largest to smallest retained singular
 *        value; infinity when no singular values are retained
 */
public record MinimumNormLeastSquaresResult(
        Vector solution,
        double residualNorm,
        int rank,
        double retainedConditionEstimate) {

    public MinimumNormLeastSquaresResult {
        Objects.requireNonNull(solution, "solution");
        if (!Double.isFinite(residualNorm) || residualNorm < 0.0)
            throw new IllegalArgumentException("residualNorm must be finite and non-negative");
        if (rank < 0 || rank > solution.size())
            throw new IllegalArgumentException("rank must be between zero and solution size");
        if (Double.isNaN(retainedConditionEstimate) || retainedConditionEstimate < 1.0)
            throw new IllegalArgumentException("retainedConditionEstimate must be at least one");
    }
}
