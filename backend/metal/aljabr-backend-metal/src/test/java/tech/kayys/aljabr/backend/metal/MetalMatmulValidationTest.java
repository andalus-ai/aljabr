package tech.kayys.aljabr.backend.metal;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.memory.CpuBuffer;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Regression tests for Metal matmul validation ordering.
 *
 * <p>The injected output allocator makes it observable that malformed inputs
 * are rejected before native output staging is allocated.</p>
 */
class MetalMatmulValidationTest {

    @Test
    void rejectsMismatchedInnerDimensionsBeforeAllocatingNativeOutput() {
        AtomicInteger outputAllocations = new AtomicInteger();
        try (MetalComputeBackend backend = new MetalComputeBackend(sizeBytes -> {
            outputAllocations.incrementAndGet();
            return new CpuBuffer(sizeBytes);
        });
                Tensor left = TensorFactory.of(new float[] {
                        1f, 2f, 3f,
                        4f, 5f, 6f
                }, backend, 2, 3);
                Tensor right = TensorFactory.of(new float[] {
                        1f, 2f,
                        3f, 4f
                }, backend, 2, 2)) {

            assertThrows(IllegalArgumentException.class, () -> backend.matmul(left, right));
            assertEquals(0, outputAllocations.get(),
                    "invalid dimensions must be rejected before output staging allocation");
        }
    }

    @Test
    void rejectsRankOneInputsBeforeAllocatingNativeOutput() {
        AtomicInteger outputAllocations = new AtomicInteger();
        try (MetalComputeBackend backend = new MetalComputeBackend(sizeBytes -> {
            outputAllocations.incrementAndGet();
            return new CpuBuffer(sizeBytes);
        });
                Tensor left = TensorFactory.of(new float[] {1f, 2f, 3f}, backend, 3);
                Tensor right = TensorFactory.of(new float[] {
                        1f, 2f,
                        3f, 4f,
                        5f, 6f
                }, backend, 3, 2)) {

            assertThrows(IllegalArgumentException.class, () -> backend.matmul(left, right));
            assertEquals(0, outputAllocations.get(),
                    "rank validation must happen before output staging allocation");
        }
    }
}
