package tech.kayys.aljabr.linalg;

import java.util.Arrays;
import java.util.Objects;

/**
 * Immutable diagnostics for a full-column-rank least-squares solve with
 * multiple right-hand sides.
 *
 * @param solution solution in the original, unpermuted variable order
 * @param residualNorms Euclidean residual norm for each right-hand-side column
 * @param rank estimated numerical rank of the factorized matrix
 * @param diagonalConditionEstimate ratio of largest to smallest absolute
 *        diagonal entry in the leading triangular factor; an indicator,
 *        not a rigorous matrix condition number
 */
public record LeastSquaresMatrixResult(
        Matrix solution,
        double[] residualNorms,
        int rank,
        double diagonalConditionEstimate) implements LeastSquaresMatrixSolution {

    @Override
    public ConditioningEstimate conditioning() {
        return ConditioningEstimate.triangularDiagonalSpread(diagonalConditionEstimate);
    }

    public LeastSquaresMatrixResult {
        Objects.requireNonNull(solution, "solution");
        Objects.requireNonNull(residualNorms, "residualNorms");
        residualNorms = Arrays.copyOf(residualNorms, residualNorms.length);
        if (rank < 0 || rank != solution.rows())
            throw new IllegalArgumentException("rank must equal the solution row count");
        if (residualNorms.length != solution.columns())
            throw new IllegalArgumentException("one residual norm is required per solution column");
        for (double residualNorm : residualNorms) {
            if (!Double.isFinite(residualNorm) || residualNorm < 0.0)
                throw new IllegalArgumentException("residual norms must be finite and non-negative");
        }
        if (Double.isNaN(diagonalConditionEstimate) || diagonalConditionEstimate < 1.0)
            throw new IllegalArgumentException("diagonalConditionEstimate must be at least one");
    }

    /** QR diagonal-spread indicator; not a spectral condition number. */
    @Override
    public double conditionEstimate() {
        return diagonalConditionEstimate;
    }

    /** Returns a defensive copy of the per-column residual norms. */
    @Override
    public double[] residualNorms() {
        return Arrays.copyOf(residualNorms, residualNorms.length);
    }
}
