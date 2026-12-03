package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Computes minimum-Euclidean-norm least-squares solutions with the
 * Moore-Penrose pseudoinverse.
 *
 * <p>This is the robust dense reference path for rank-deficient and
 * underdetermined systems. It delegates factorization and tolerance-based
 * singular-value truncation to {@link SingularValueDecomposition}; it does not
 * alter the full-column-rank contract of {@link PivotedQRDecomposition}.</p>
 */
public final class MinimumNormLeastSquares {
    private MinimumNormLeastSquares() {
    }

    public static MinimumNormLeastSquaresResult solve(Matrix matrix, Vector rightHandSide) {
        return solve(matrix, rightHandSide,
                NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    public static MinimumNormLeastSquaresResult solve(
            Matrix matrix, Vector rightHandSide, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        Objects.requireNonNull(tolerance, "tolerance");
        if (rightHandSide.size() != matrix.rows())
            throw new IllegalArgumentException(
                    "right-hand side size must equal matrix row count");

        SingularValueDecomposition svd = SingularValueDecomposition.factor(matrix, tolerance);
        Vector solution = svd.solve(rightHandSide);
        double residualNorm = matrix.multiply(solution).subtract(rightHandSide).norm2();
        int rank = svd.rank();
        double[] singularValues = svd.singularValues();
        double conditionEstimate = rank == 0
                ? Double.POSITIVE_INFINITY
                : singularValues[0] / singularValues[rank - 1];

        return new MinimumNormLeastSquaresResult(
                solution, residualNorm, rank, conditionEstimate);
    }
}
