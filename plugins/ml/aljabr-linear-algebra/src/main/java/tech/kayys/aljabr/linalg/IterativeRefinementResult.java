package tech.kayys.aljabr.linalg;

import java.util.Objects;

/** Outcome and backward-error diagnostics for an LU iterative-refinement solve. */
public record IterativeRefinementResult(
        Vector solution,
        int iterations,
        double initialBackwardError,
        double finalBackwardError,
        boolean converged) {
    public IterativeRefinementResult {
        Objects.requireNonNull(solution, "solution");
        if (iterations < 0) throw new IllegalArgumentException("iterations must be non-negative");
        if (Double.isNaN(initialBackwardError) || initialBackwardError < 0.0)
            throw new IllegalArgumentException("initialBackwardError must be non-negative");
        if (Double.isNaN(finalBackwardError) || finalBackwardError < 0.0)
            throw new IllegalArgumentException("finalBackwardError must be non-negative");
    }
}
