package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Immutable result of an SVD least-squares solve.
 *
 * @param solution minimum-norm solution in the original variable order
 * @param residualNorm Euclidean norm of {@code A*solution - b}
 * @param rank numerical rank retained by the SVD tolerance
 * @param conditionEstimate spectral condition estimate over retained singular directions
 */
public record SvdLeastSquaresResult(
        Vector solution,
        double residualNorm,
        int rank,
        double conditionEstimate) implements LeastSquaresVectorSolution {

    @Override
    public ConditioningEstimate conditioning() {
        return ConditioningEstimate.retainedSingularSpectrum(conditionEstimate);
    }

    public SvdLeastSquaresResult {
        Objects.requireNonNull(solution, "solution");
        if (!Double.isFinite(residualNorm) || residualNorm < 0.0)
            throw new IllegalArgumentException("residualNorm must be finite and non-negative");
        if (rank < 0 || rank > solution.size())
            throw new IllegalArgumentException("rank must be between zero and solution dimension");
        if (Double.isNaN(conditionEstimate) || conditionEstimate < 1.0)
            throw new IllegalArgumentException("conditionEstimate must be at least one");
    }
}
