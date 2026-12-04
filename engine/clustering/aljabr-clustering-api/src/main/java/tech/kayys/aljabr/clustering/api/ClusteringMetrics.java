package tech.kayys.aljabr.clustering.api;

import java.util.Objects;

/**
 * Objective value produced by a clustering run.
 *
 * @param objectiveName stable, human-readable objective identifier
<<<<<<< HEAD
 * @param objectiveValue objective value; lower is better for the named objective
=======
 * @param objectiveValue objective evaluated over the final returned centroids
 *                        and the assignments exposed by {@link ClusteringResult#clusterOf(long)};
 *                        lower is better for the named objective
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
 */
public record ClusteringMetrics(String objectiveName, double objectiveValue) {
    public ClusteringMetrics {
        Objects.requireNonNull(objectiveName, "objectiveName must not be null");
        if (objectiveName.isBlank()) {
            throw new IllegalArgumentException("objectiveName must not be blank");
        }
        if (!Double.isFinite(objectiveValue)) {
            throw new IllegalArgumentException("objectiveValue must be finite");
        }
    }
}
