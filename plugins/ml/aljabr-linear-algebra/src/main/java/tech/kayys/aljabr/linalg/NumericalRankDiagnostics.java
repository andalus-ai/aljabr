package tech.kayys.aljabr.linalg;

/**
 * Common numerical-rank diagnostics for a matrix factorization.
 *
 * <p>{@code threshold} is the absolute cutoff used by the producing algorithm.
 * Its scale and interpretation remain algorithm-specific: QR variants use a
 * trailing-column norm scale, while SVD uses a singular-value scale. Equal
 * thresholds therefore do not imply equivalent rank decisions across
 * algorithms.</p>
 *
 * @param rank estimated numerical rank
 * @param dimension number of columns in the original matrix
 * @param rankThreshold absolute algorithm-specific cutoff used for the rank decision
 */
public record NumericalRankDiagnostics(int rank, int dimension, double rankThreshold) {

    public NumericalRankDiagnostics {
        if (dimension < 0) throw new IllegalArgumentException("dimension must be non-negative");
        if (rank < 0 || rank > dimension)
            throw new IllegalArgumentException("rank must be between zero and dimension");
        if (!Double.isFinite(rankThreshold) || rankThreshold < 0.0)
            throw new IllegalArgumentException("rankThreshold must be finite and non-negative");
    }

    /** Dimension of the right null space under the producing tolerance. */
    public int nullity() {
        return dimension - rank;
    }

    /** Whether every column is retained by the producing rank decision. */
    public boolean isFullColumnRank() {
        return rank == dimension;
    }
}
