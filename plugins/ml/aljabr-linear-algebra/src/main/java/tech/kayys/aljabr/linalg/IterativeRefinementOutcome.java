package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Detailed outcome of an iterative refinement solve.
 *
 * @param result numerical result and backward-error diagnostics
 * @param termination reason the refinement process stopped
 */
public record IterativeRefinementOutcome(
        IterativeRefinementResult result,
        IterativeRefinementTermination termination) {
    public IterativeRefinementOutcome {
        Objects.requireNonNull(result, "result");
        Objects.requireNonNull(termination, "termination");
        if (result.converged() != (termination == IterativeRefinementTermination.CONVERGED))
            throw new IllegalArgumentException("termination must agree with result convergence");
    }
}
