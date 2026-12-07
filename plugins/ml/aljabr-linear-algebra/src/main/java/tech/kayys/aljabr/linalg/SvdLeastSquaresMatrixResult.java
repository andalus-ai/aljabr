package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Diagnostics for an SVD-based minimum-norm least-squares solve with
 * multiple right-hand sides.
 *
 * @param solution minimum-norm solution matrix in the original variable order
 * @param residualNorms Euclidean residual norm for each right-hand-side column
 * @param rank numerical rank under the decomposition tolerance
 * @param conditionEstimate ratio of largest to smallest retained singular value;
 *        positive infinity when the numerical rank is zero
 */
public record SvdLeastSquaresMatrixResult(
        Matrix solution,
        double[] residualNorms,
        int rank,
        double conditionEstimate) implements LeastSquaresMatrixSolution {

    @Override
    public ConditioningEstimate conditioning() {
        return ConditioningEstimate.retainedSingularSpectrum(conditionEstimate);
    }

    public SvdLeastSquaresMatrixResult {
        Objects.requireNonNull(solution, "solution");
        Objects.requireNonNull(residualNorms, "residualNorms");
        residualNorms = residualNorms.clone();
        if (rank < 0 || rank > solution.rows())
            throw new IllegalArgumentException("rank must be between zero and the solution row count");
        if (residualNorms.length != solution.columns())
            throw new IllegalArgumentException("one residual norm is required per right-hand side");
        for (double residualNorm : residualNorms) {
            if (Double.isNaN(residualNorm) || residualNorm < 0.0)
                throw new IllegalArgumentException("residual norms must be non-negative and not NaN");
        }
        if (Double.isNaN(conditionEstimate) || conditionEstimate < 1.0)
            throw new IllegalArgumentException("conditionEstimate must be at least one");
    }

    @Override
    public double[] residualNorms() {
        return residualNorms.clone();
    }
}
