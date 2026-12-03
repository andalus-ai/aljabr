package tech.kayys.aljabr.linalg;

import java.util.Objects;

/** Outcome and normwise/componentwise backward-error diagnostics for an LU refinement solve. */
public record IterativeRefinementResult(
        Vector solution,
        int iterations,
        double initialBackwardError,
        double finalBackwardError,
        double initialComponentwiseBackwardError,
        double finalComponentwiseBackwardError,
        boolean converged) {
    public IterativeRefinementResult {
        Objects.requireNonNull(solution, "solution");
        if (iterations < 0) throw new IllegalArgumentException("iterations must be non-negative");
        requireNonNegative(initialBackwardError, "initialBackwardError");
        requireNonNegative(finalBackwardError, "finalBackwardError");
        requireNonNegative(initialComponentwiseBackwardError, "initialComponentwiseBackwardError");
        requireNonNegative(finalComponentwiseBackwardError, "finalComponentwiseBackwardError");
    }

    private static void requireNonNegative(double value, String name) {
        if (Double.isNaN(value) || value < 0.0)
            throw new IllegalArgumentException(name + " must be non-negative");
    }
}
