package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Immutable, algorithm-neutral snapshot of the shared factorization diagnostics.
 *
 * <p>The rank threshold retains the producing algorithm's scale and meaning,
 * and the conditioning estimate retains its explicit kind. Algorithm-specific
 * details such as pivot magnitudes and convergence history remain on the
 * decomposition that produced them.</p>
 *
 * @param numericalRank numerical-rank decision and its algorithm-specific threshold
 * @param conditioning typed condition-related estimate
 */
public record FactorizationDiagnostics(
        NumericalRankDiagnostics numericalRank,
        ConditioningEstimate conditioning) {

    public FactorizationDiagnostics {
        Objects.requireNonNull(numericalRank, "numericalRank");
        Objects.requireNonNull(conditioning, "conditioning");
    }

    public int rank() {
        return numericalRank.rank();
    }

    public int dimension() {
        return numericalRank.dimension();
    }

    public double rankThreshold() {
        return numericalRank.rankThreshold();
    }

    public int nullity() {
        return numericalRank.nullity();
    }

    public boolean isFullColumnRank() {
        return numericalRank.isFullColumnRank();
    }
}
