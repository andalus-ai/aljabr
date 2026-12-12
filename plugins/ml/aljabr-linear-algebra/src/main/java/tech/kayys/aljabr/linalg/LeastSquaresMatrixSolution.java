package tech.kayys.aljabr.linalg;

/**
 * Common read-only contract for multiple-right-hand-side least-squares results.
 *
 * <p>The condition estimate is intentionally algorithm-specific: QR variants
 * report a triangular diagonal-spread indicator, while SVD reports the
 * condition number over retained singular directions. It must not be used to
 * compare algorithms as though every implementation returned the same
 * mathematical condition number.</p>
 */
public interface LeastSquaresMatrixSolution {
    /** Solution matrix, with one column per right-hand side. */
    Matrix solution();

    /** Defensive copy of the Euclidean residual norm for each right-hand side. */
    double[] residualNorms();

    /** Numerical rank estimated by the factorization. */
    int rank();

    /**
     * Algorithm-specific conditioning diagnostic. See the concrete result
     * type for its precise definition.
     */
    double conditionEstimate();

    /**
     * Returns a common diagnostics snapshot with one residual norm per RHS.
     */
    default LeastSquaresDiagnostics diagnostics() {
        return new LeastSquaresDiagnostics(rank(), solution().rows(), conditioning(),
                java.util.Arrays.stream(residualNorms()).boxed().toList());
    }

    /** Typed interpretation of {@link #conditionEstimate()}. */
    default ConditioningEstimate conditioning() {
        return ConditioningEstimate.unspecified(conditionEstimate());
    }
}
