package tech.kayys.aljabr.backend.testkit;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Assertions;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Shared behavioral contract for axis-wise MAX implementations and explicit
 * CPU fallbacks. This lives in test fixtures so production backend APIs remain
 * independent of test infrastructure.
 */
public final class AxisMaxBackendContract {

    private AxisMaxBackendContract() {
    }

    public enum ResultOwnership {
        SELECTED_BACKEND,
        CPU_FALLBACK
    }

    public static void assertAxisMaxContract(
            ComputeBackend backend,
            ResultOwnership ownership) {
        assertBasicReduction(backend, ownership);
        assertIndexedWinners(backend, ownership);
        assertTransposedLogicalOrder(backend, ownership);
        assertInvalidInputs(backend);
    }

    private static void assertBasicReduction(
            ComputeBackend backend,
            ResultOwnership ownership) {
        try (Tensor input = TensorFactory.of(
                        new float[] {1f, 7f, 3f, 4f, 2f, 6f}, backend, 2, 3);
                Tensor rowMaxima = backend.max(input, 1, true);
                Tensor columnMaxima = backend.max(input, -2, false)) {
            assertArrayEquals(new long[] {2, 1}, rowMaxima.shape().dims());
            assertArrayEquals(new float[] {7f, 6f}, rowMaxima.toFloatArray(), 0f);
            assertArrayEquals(new long[] {3}, columnMaxima.shape().dims());
            assertArrayEquals(new float[] {4f, 7f, 6f}, columnMaxima.toFloatArray(), 0f);
            assertOwnership(backend, rowMaxima, ownership);
            assertOwnership(backend, columnMaxima, ownership);
        }
    }

    private static void assertIndexedWinners(
            ComputeBackend backend,
            ResultOwnership ownership) {
        try (Tensor input = TensorFactory.of(
                new float[] {1f, 7f, 7f, 4f, 2f, 6f}, backend, 2, 3)) {
            ComputeBackend.AxisMaxReductionResult result = backend.maxWithIndex(input, 1, true);
            try (Tensor maxima = result.values()) {
                assertArrayEquals(new long[] {2, 1}, maxima.shape().dims());
                assertArrayEquals(new float[] {7f, 6f}, maxima.toFloatArray(), 0f);
                assertEquals(1, result.axis());
                Assertions.assertTrue(result.keepDim());
                // Equal maxima in the first row select the first logical element.
                assertArrayEquals(new long[] {1L, 5L}, result.winningIndices());
                assertOwnership(backend, maxima, ownership);
            }
        }
    }

    private static void assertTransposedLogicalOrder(
            ComputeBackend backend,
            ResultOwnership ownership) {
        try (Tensor input = TensorFactory.of(
                        new float[] {1f, 8f, 3f, 4f, 2f, 6f}, backend, 2, 3);
                Tensor transposed = input.transpose(0, 1)) {
            // The backend transpose must preserve logical strides when it wraps
            // the CPU fallback result; storage order is intentionally different.
            assertArrayEquals(new float[] {1f, 4f, 8f, 2f, 3f, 6f},
                    transposed.toFloatArray(), 0f);
            ComputeBackend.AxisMaxReductionResult result =
                    backend.maxWithIndex(transposed, -1, false);
            try (Tensor maxima = result.values()) {
                assertArrayEquals(new long[] {3}, maxima.shape().dims());
                assertArrayEquals(new float[] {4f, 8f, 6f}, maxima.toFloatArray(), 0f);
                assertEquals(1, result.axis());
                Assertions.assertFalse(result.keepDim());
                // Indices are flattened in the view's logical order, not storage order.
                assertArrayEquals(new long[] {1L, 2L, 5L}, result.winningIndices());
                assertOwnership(backend, maxima, ownership);
            }
        }
    }

    private static void assertInvalidInputs(ComputeBackend backend) {
        try (Tensor empty = TensorFactory.of(new float[0], backend, 2, 0, 3);
                Tensor nan = TensorFactory.of(
                        new float[] {1f, Float.NaN, 3f, 4f}, backend, 2, 2)) {
            assertThrows(IllegalArgumentException.class, () -> backend.max(empty, 1, false));
            assertThrows(IllegalArgumentException.class, () -> backend.maxWithIndex(nan, 1, false));
        }
    }

    private static void assertOwnership(
            ComputeBackend selectedBackend,
            Tensor result,
            ResultOwnership ownership) {
        if (ownership == ResultOwnership.SELECTED_BACKEND) {
            assertSame(selectedBackend, result.backend(),
                    "The backend must retain ownership of its result");
        } else {
            assertNotSame(selectedBackend, result.backend(),
                    "A fallback result must identify the backend that actually executed it");
            assertEquals(tech.kayys.aljabr.core.tensor.DeviceType.CPU, result.device(),
                    "CPU fallback results must report CPU execution");
        }
    }
}
