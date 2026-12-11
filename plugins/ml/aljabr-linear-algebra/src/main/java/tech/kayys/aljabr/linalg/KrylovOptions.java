package tech.kayys.aljabr.linalg;

/**
 * Stopping criteria shared by the Krylov solvers.
 *
 * <p>A solve is converged when the true residual satisfies
 * {@code ||b - A*x||_2 <= max(relativeTolerance * ||b||_2, absoluteTolerance)}.
 * At least one tolerance must be positive; otherwise only an exactly zero
 * residual could ever stop the iteration.</p>
 *
 * @param maxIterations maximum number of operator applications (Arnoldi or CG steps); must be positive
 * @param relativeTolerance tolerance relative to {@code ||b||_2}; finite and non-negative
 * @param absoluteTolerance absolute residual tolerance; finite and non-negative
 */
public record KrylovOptions(int maxIterations, double relativeTolerance, double absoluteTolerance) {

    public KrylovOptions {
        if (maxIterations <= 0) throw new IllegalArgumentException("maxIterations must be positive");
        if (!Double.isFinite(relativeTolerance) || relativeTolerance < 0.0)
            throw new IllegalArgumentException("relativeTolerance must be finite and non-negative");
        if (!Double.isFinite(absoluteTolerance) || absoluteTolerance < 0.0)
            throw new IllegalArgumentException("absoluteTolerance must be finite and non-negative");
        if (relativeTolerance == 0.0 && absoluteTolerance == 0.0)
            throw new IllegalArgumentException("at least one tolerance must be positive");
    }

    /**
     * Returns defaults suited to a system of order {@code size}: relative
     * tolerance {@code 1e-10}, no absolute tolerance, and
     * {@code max(100, 10*size)} iterations.
     */
    public static KrylovOptions forSize(int size) {
        if (size <= 0) throw new IllegalArgumentException("size must be positive");
        return new KrylovOptions(Math.max(100, 10 * size), 1.0e-10, 0.0);
    }
}
