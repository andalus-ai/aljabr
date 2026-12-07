package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Immutable result of a full-column-rank least-squares solve.
 *
 * @param solution solution in the original, unpermuted variable order
 * @param residualNorm Euclidean norm of {@code A*solution - b}
 * @param rank estimated numerical rank of the factorized matrix
 * @param diagonalConditionEstimate ratio of largest to smallest absolute
 *        diagonal entry in the leading triangular factor; an indicator,
 *        not a rigorous matrix condition number
 */
public record LeastSquaresResult(
        Vector solution,
        double residualNorm,
        int rank,
        double diagonalConditionEstimate) implements LeastSquaresVectorSolution {

    @Override
    public double conditionEstimate() {
        return diagonalConditionEstimate;
    }

    @Override
    public ConditioningEstimate conditioning() {
        return ConditioningEstimate.triangularDiagonalSpread(diagonalConditionEstimate);
    }

    public LeastSquaresResult {
        Objects.requireNonNull(solution, "solution");
        if (!Double.isFinite(residualNorm) || residualNorm < 0.0)
            throw new IllegalArgumentException("residualNorm must be finite and non-negative");
        if (rank < 0 || rank != solution.size())
            throw new IllegalArgumentException("rank must equal the full solution dimension");
        if (Double.isNaN(diagonalConditionEstimate) || diagonalConditionEstimate < 1.0)
            throw new IllegalArgumentException("diagonalConditionEstimate must be at least one");
    }
}
