package tech.kayys.aljabr.linalg;

import java.util.List;
import java.util.Objects;

/**
 * Immutable, algorithm-neutral diagnostics for a least-squares solution.
 *
 * <p>Residual norms are reported as computed, without assigning a pass/fail
 * quality threshold. Their interpretation depends on the scale of the
 * original right-hand sides, which is not retained by every result type.</p>
 *
 * @param rank numerical rank reported by the factorization
 * @param dimension number of unknowns
 * @param conditioning typed algorithm-specific conditioning estimate
 * @param residualNorms Euclidean residual norm for each right-hand side
 */
public record LeastSquaresDiagnostics(
        int rank,
        int dimension,
        ConditioningEstimate conditioning,
        List<Double> residualNorms) {

    public LeastSquaresDiagnostics {
        if (dimension < 0) throw new IllegalArgumentException("dimension must be non-negative");
        if (rank < 0 || rank > dimension)
            throw new IllegalArgumentException("rank must be between zero and dimension");
        Objects.requireNonNull(conditioning, "conditioning");
        residualNorms = List.copyOf(Objects.requireNonNull(residualNorms, "residualNorms"));
        for (double residualNorm : residualNorms) {
            if (!Double.isFinite(residualNorm) || residualNorm < 0.0)
                throw new IllegalArgumentException("residual norms must be finite and non-negative");
        }
    }

    /** Largest residual norm among the supplied right-hand sides, or zero when none exist. */
    public double maxResidualNorm() {
        return residualNorms.stream().mapToDouble(Double::doubleValue).max().orElse(0.0);
    }

    /** Whether every unknown dimension is retained by the numerical-rank decision. */
    public boolean isFullColumnRank() {
        return rank == dimension;
    }

    /** Rank-derived status; this does not imply that residuals meet an application tolerance. */
    public SolutionStatus status() {
        if (rank == 0 && dimension > 0) return SolutionStatus.ZERO_RANK;
        return rank == dimension ? SolutionStatus.FULL_COLUMN_RANK : SolutionStatus.RANK_DEFICIENT;
    }

    public enum SolutionStatus {
        FULL_COLUMN_RANK,
        RANK_DEFICIENT,
        ZERO_RANK
    }
}
