package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Outcome of a Krylov solve.
 *
 * <p>{@code residualNorm} is always the <em>true</em> residual
 * {@code ||b - A*x||_2} recomputed from the returned solution, never a
 * recurrence estimate, so it can be trusted even when rounding makes the
 * recurrence drift. The returned solution is the best iterate available at
 * termination, including after {@link Termination#MAX_ITERATIONS} and
 * {@link Termination#BREAKDOWN}; check {@link #converged()} before using it
 * as a solution.</p>
 *
 * @param solution the final iterate
 * @param iterations number of operator applications (CG steps or Arnoldi steps) performed
 * @param termination why the iteration stopped
 * @param residualNorm the true residual norm {@code ||b - A*x||_2}
 * @param relativeResidualNorm {@code residualNorm / ||b||_2}; zero for an exact solve of {@code b = 0}
 */
public record KrylovResult(
        Vector solution,
        int iterations,
        Termination termination,
        double residualNorm,
        double relativeResidualNorm) {

    /** Reason an iteration stopped. */
    public enum Termination {
        /** The true residual met the requested tolerance. */
        CONVERGED,
        /** The iteration limit was reached before the tolerance was met. */
        MAX_ITERATIONS,
        /**
         * The method cannot continue: for conjugate gradients non-positive
         * curvature or a non-positive-definite preconditioner (the operator
         * is not symmetric positive definite); for GMRES a singular
         * least-squares system; for either, a non-finite intermediate value.
         */
        BREAKDOWN
    }

    public KrylovResult {
        Objects.requireNonNull(solution, "solution");
        Objects.requireNonNull(termination, "termination");
        if (iterations < 0) throw new IllegalArgumentException("iterations must be non-negative");
        if (Double.isNaN(residualNorm) || residualNorm < 0.0)
            throw new IllegalArgumentException("residualNorm must be non-negative");
        if (Double.isNaN(relativeResidualNorm) || relativeResidualNorm < 0.0)
            throw new IllegalArgumentException("relativeResidualNorm must be non-negative");
    }

    /** Returns whether the requested tolerance was met. */
    public boolean converged() { return termination == Termination.CONVERGED; }
}
