package tech.kayys.aljabr.clustering.api;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Result of fitting a clustering algorithm.
 *
 * <p>The result owns its centroid tensor and must be closed by the caller.
 * The tensor returned by {@link #centroids()} is borrowed and remains valid
 * only until this result is closed. Assignment lookup is long-indexed so the
 * public contract is not restricted to Java array-sized datasets.</p>
<<<<<<< HEAD
=======
 *
 * <p>Each assignment identifies a nearest centroid in the returned centroid
 * tensor under the algorithm's configured distance metric. If multiple
 * centroids are equally near, the lowest centroid index wins. The reported
 * objective is evaluated using these same final centroids and assignments;
 * it must not describe an earlier iteration. All accessors are valid only while
 * the result is open; calling them after {@link #close()} must fail with an
 * {@link IllegalStateException}. Closing a result more than once is safe.</p>
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
 */
public interface ClusteringResult extends AutoCloseable {
    /** Returns the owned [clusterCount, dimensions] centroid tensor as a borrow. */
    Tensor centroids();

    long sampleCount();

    int clusterCount();

<<<<<<< HEAD
    /** Returns the assigned cluster index for the given sample. */
=======
    /**
     * Returns the nearest-centroid assignment for the sample. Equal-distance
     * ties are resolved in favor of the lowest centroid index.
     */
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    int clusterOf(long sampleIndex);

    ClusteringMetrics metrics();

    ClusteringMetadata metadata();

    @Override
    void close();
}
