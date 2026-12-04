package tech.kayys.aljabr.clustering.api;

import java.util.Objects;

/**
 * Reproducibility and execution metadata for a completed clustering run.
 *
 * @param algorithmId stable algorithm identifier
<<<<<<< HEAD
 * @param iterations number of completed algorithm iterations or epochs
 * @param seed random seed used by the algorithm
 * @param converged whether the algorithm's configured convergence condition was met
=======
 * @param iterations number of completed algorithm iterations or epochs; the
 *                   unit is algorithm-specific and is not a batch count
 * @param seed random seed used by the algorithm
 * @param converged whether the algorithm's configured convergence condition
 *                   was met; fixed-budget algorithms that do not evaluate a
 *                   convergence condition report {@code false}
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
 */
public record ClusteringMetadata(
        String algorithmId,
        int iterations,
        long seed,
        boolean converged) {
    public ClusteringMetadata {
        Objects.requireNonNull(algorithmId, "algorithmId must not be null");
        if (algorithmId.isBlank()) {
            throw new IllegalArgumentException("algorithmId must not be blank");
        }
        if (iterations < 0) {
            throw new IllegalArgumentException("iterations must not be negative");
        }
    }
}
