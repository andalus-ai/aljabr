package tech.kayys.aljabr.backend.testkit;

import org.junit.jupiter.api.Assertions;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Shared failure-semantics contract for invalid tensor shapes and view bounds.
 *
 * <p>Assertions cover exception categories rather than backend-specific
 * messages, which are diagnostic details and may differ between providers.</p>
 */
public final class TensorFailureBackendContract {

    private TensorFailureBackendContract() {
    }

    /** Runs all failure checks supported by this contract. */
    public static void assertInvalidShapeOperationsRejected(ComputeBackend backend) {
        assertInvalidViewOperationsRejected(backend);
        assertIncompatibleMatmulRejected(backend);
    }

    /**
     * Checks invalid reshape element counts and out-of-bounds slices.
     * These operations are commonly delegated by hybrid backends.
     */
    public static void assertInvalidViewOperationsRejected(ComputeBackend backend) {
        java.util.Objects.requireNonNull(backend, "backend");
        try (Tensor matrix = TensorFactory.of(new float[] {
                1f, 2f,
                3f, 4f
        }, backend, 2, 2)) {
            Assertions.assertThrows(IllegalArgumentException.class,
                    () -> backend.reshape(matrix, 3),
                    "reshape must reject a target shape with a different element count");

            Assertions.assertThrows(IllegalArgumentException.class,
                    () -> backend.slice(matrix, new long[] {1, 0}, new long[] {2, 2}),
                    "slice must reject a range extending beyond the source dimensions");
        }
    }

    /**
     * Checks incompatible matrix dimensions. Use only with providers whose
     * matmul path validates dimensions before native dispatch.
     */
    public static void assertIncompatibleMatmulRejected(ComputeBackend backend) {
        java.util.Objects.requireNonNull(backend, "backend");
        try (Tensor left = TensorFactory.of(new float[] {
                1f, 2f, 3f,
                4f, 5f, 6f
        }, backend, 2, 3);
                Tensor right = TensorFactory.of(new float[] {
                        1f, 2f,
                        3f, 4f
                }, backend, 2, 2)) {
            Assertions.assertThrows(IllegalArgumentException.class,
                    () -> backend.matmul(left, right),
                    "matrix multiplication must reject incompatible inner dimensions");
        }
    }
}
