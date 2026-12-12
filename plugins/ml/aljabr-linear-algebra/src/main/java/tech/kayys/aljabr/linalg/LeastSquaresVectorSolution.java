package tech.kayys.aljabr.linalg;

/**
 * Common read-only contract for a single-right-hand-side least-squares result.
 *
 * <p>The condition estimate is algorithm-specific. QR variants expose a
 * triangular diagonal-spread indicator; SVD exposes a retained-spectrum
 * condition estimate. These values are not interchangeable mathematical
 * condition numbers.</p>
 */
public interface LeastSquaresVectorSolution {
    /** Solution in the original variable order. */
    Vector solution();

    /** Euclidean norm of the residual {@code A*x-b}. */
    double residualNorm();

    /** Numerical rank estimated by the factorization. */
    int rank();

    /** Algorithm-specific conditioning diagnostic. */
    double conditionEstimate();

    /**
     * Returns a common diagnostics snapshot for this solution.
     * The residual is exposed as a single-element list.
     */
    default LeastSquaresDiagnostics diagnostics() {
        return new LeastSquaresDiagnostics(rank(), solution().size(), conditioning(),
                java.util.List.of(residualNorm()));
    }

    /** Typed interpretation of {@link #conditionEstimate()}. */
    default ConditioningEstimate conditioning() {
        return ConditioningEstimate.unspecified(conditionEstimate());
    }
}
