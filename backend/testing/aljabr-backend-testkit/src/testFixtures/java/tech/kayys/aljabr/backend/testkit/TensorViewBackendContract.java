package tech.kayys.aljabr.backend.testkit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

import org.junit.jupiter.api.Assertions;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Backend-neutral logical-value contract for composed tensor views.
 *
 * <p>The contract checks observable tensor semantics independently of storage
 * representation. Backend ownership is configurable because hybrid backends
 * may intentionally return CPU-owned results for delegated operations.</p>
 */
public final class TensorViewBackendContract {

    /** Expected owner of the result produced by the final reshape. */
    public enum ResultOwnership {
        SELECTED_BACKEND,
        CPU_FALLBACK
    }

    private TensorViewBackendContract() {
    }

    /**
     * Verifies transpose, slice, and reshape composition and expects the
     * selected backend to own the final result.
     */
    public static void assertTransposeSliceReshapeContract(ComputeBackend backend) {
        assertTransposeSliceReshapeContract(backend, ResultOwnership.SELECTED_BACKEND);
    }

    /**
     * Verifies that transpose, slice, and reshape compose in logical
     * row-major order even when the intermediate slice is non-contiguous.
     */
    public static void assertTransposeSliceReshapeContract(
            ComputeBackend backend, ResultOwnership resultOwnership) {
        java.util.Objects.requireNonNull(backend, "backend");
        java.util.Objects.requireNonNull(resultOwnership, "resultOwnership");
        try (Tensor input = TensorFactory.of(new float[] {
                0f, 1f, 2f, 3f,
                4f, 5f, 6f, 7f,
                8f, 9f, 10f, 11f
        }, backend, 3, 4);
                Tensor transposed = backend.transpose(input, 0, 1);
                Tensor sliced = backend.slice(
                        transposed, new long[] {1, 1}, new long[] {2, 2});
                Tensor reshaped = backend.reshape(sliced, 4)) {

            assertArrayEquals(new long[] {4, 3}, transposed.shape().dims());
            assertArrayEquals(new float[] {
                    0f, 4f, 8f,
                    1f, 5f, 9f,
                    2f, 6f, 10f,
                    3f, 7f, 11f
            }, transposed.toFloatArray(), 0f);

            assertArrayEquals(new long[] {2, 2}, sliced.shape().dims());
            assertArrayEquals(new float[] {5f, 9f, 6f, 10f},
                    sliced.toFloatArray(), 0f);

            assertArrayEquals(new long[] {4}, reshaped.shape().dims());
            assertArrayEquals(new float[] {5f, 9f, 6f, 10f},
                    reshaped.toFloatArray(), 0f);

            Class<?> expectedOwner = resultOwnership == ResultOwnership.CPU_FALLBACK
                    ? CpuBackend.class : backend.getClass();
            Assertions.assertEquals(expectedOwner, reshaped.backend().getClass(),
                    "The final result must retain the ownership declared by the backend contract");
        }
    }
}
