package tech.kayys.aljabr.backend.testkit;

import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Assertions;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Shared failure-semantics contract for invalid tensor shapes and view bounds.
 *
 * <p>This contract intentionally checks exception categories rather than
 * backend-specific messages, which are diagnostic details and may differ
 * between implementations.</p>
 */
public final class TensorFailureBackendContract {

    private TensorFailureBackendContract() {
    }

    /**
     * Verifies that incompatible element counts, out-of-bounds slices, and
     * incompatible matrix multiplication dimensions are rejected.
     */
    public static void assertInvalidShapeOperationsRejected(ComputeBackend backend) {
        java.util.Objects.requireNonNull(backend, "backend");
        try (Tensor matrix = TensorFactory.of(new float[] {
                1f, 2f,
                3f, 4f
        }, backend, 2, 2);
                Tensor left = TensorFactory.of(new float[] {
                        1f, 2f, 3f,
                        4f, 5f, 6f
                }, backend, 2, 3);
                Tensor right = TensorFactory.of(new float[] {
                        1f, 2f,
                        3f, 4f
                }, backend, 2, 2)) {

            Assertions.assertThrows(IllegalArgumentException.class,
                    () -> backend.reshape(matrix, 3),
                    "reshape must reject a target shape with a different element count");

            Assertions.assertThrows(IllegalArgumentException.class,
                    () -> backend.slice(matrix, new long[] {1, 0}, new long[] {2, 2}),
                    "slice must reject a range extending beyond the source dimensions");

            Assertions.assertThrows(IllegalArgumentException.class,
                    () -> backend.matmul(left, right),
                    "matrix multiplication must reject incompatible inner dimensions");
        }
    }
}
