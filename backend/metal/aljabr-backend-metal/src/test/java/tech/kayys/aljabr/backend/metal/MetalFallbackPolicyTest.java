package tech.kayys.aljabr.backend.metal;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.backend.testkit.AxisMaxBackendContract;
import tech.kayys.aljabr.core.backend.ComputeBackend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import org.junit.jupiter.api.parallel.ResourceLock;

class MetalFallbackPolicyTest {

    @Test
    @ResourceLock("system-properties")
    void axisMaximumAndIndexedWinnersUseCpuFallbackWhenAllowed() {
        String previous = System.getProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.kernel.force.cpu", "true");
        try (MetalComputeBackend backend = new MetalComputeBackend();
                Tensor input = TensorFactory.of(new float[] {1f, 7f, 7f, 4f, 2f, 6f}, backend, 2, 3);
                Tensor maxima = backend.max(input, 1, true)) {
            assertEquals(backend, maxima.backend());
            assertArrayEquals(new float[] {7f, 6f}, maxima.toFloatArray(), 0f);

            ComputeBackend.AxisMaxReductionResult indexed = backend.maxWithIndex(input, 1, true);
            try (Tensor indexedValues = indexed.values()) {
                assertEquals(backend, indexedValues.backend());
                assertArrayEquals(new float[] {7f, 6f}, indexedValues.toFloatArray(), 0f);
                assertArrayEquals(new long[] {1L, 5L}, indexed.winningIndices());
            }
        } finally {
            if (previous == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previous);
        }
    }
    @Test
    @ResourceLock("system-properties")
    void axisMaximumSatisfiesSharedBackendContract() {
        String previous = System.getProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.kernel.force.cpu", "true");
        try (MetalComputeBackend backend = new MetalComputeBackend()) {
            AxisMaxBackendContract.assertAxisMaxContract(
                    backend, AxisMaxBackendContract.ResultOwnership.SELECTED_BACKEND);
        } finally {
            if (previous == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previous);
        }
    }

    @Test
    @ResourceLock("system-properties")
    void strictPolicyRejectsOperationsWhenCpuModeIsForced() {
        String previous = System.getProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.kernel.force.cpu", "true");
        try {
            MetalComputeBackend backend = new MetalComputeBackend(
                    null,
                    MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.FAIL_IF_UNSUPPORTED);
            UnsupportedOperationException failure = assertThrows(
                    UnsupportedOperationException.class,
                    () -> backend.add(null, null));
            assertTrue(failure.getMessage().contains("'add'"));
        } finally {
            if (previous == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previous);
        }
    }

    @Test
    @ResourceLock("system-properties")
    void strictPolicyRejectsAxisMaximumAndIndexedWinners() {
        String previous = System.getProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.kernel.force.cpu", "true");
        try (MetalComputeBackend backend = new MetalComputeBackend(
                    null,
                    MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.FAIL_IF_UNSUPPORTED);
                Tensor input = TensorFactory.of(
                        new float[] {1f, 7f, 3f, 4f, 2f, 6f}, backend, 2, 3)) {
            UnsupportedOperationException reductionFailure = assertThrows(
                    UnsupportedOperationException.class,
                    () -> backend.max(input, 1, true));
            assertTrue(reductionFailure.getMessage().contains("'max'"));

            UnsupportedOperationException indexedFailure = assertThrows(
                    UnsupportedOperationException.class,
                    () -> backend.maxWithIndex(input, 1, true));
            assertTrue(indexedFailure.getMessage().contains("'maxWithIndex'"));
        } finally {
            if (previous == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previous);
        }
    }

}

    @Test
    @ResourceLock("system-properties")
    void strictPolicyRejectsAxisMaximumAndIndexedWinners() {
        String previous = System.getProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.kernel.force.cpu", "true");
        try (MetalComputeBackend backend = new MetalComputeBackend(
                    null,
                    MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.FAIL_IF_UNSUPPORTED);
                Tensor input = TensorFactory.of(
                        new float[] {1f, 7f, 3f, 4f, 2f, 6f}, backend, 2, 3)) {
            UnsupportedOperationException reductionFailure = assertThrows(
                    UnsupportedOperationException.class,
                    () -> backend.max(input, 1, true));
            assertTrue(reductionFailure.getMessage().contains("'max'"));

            UnsupportedOperationException indexedFailure = assertThrows(
                    UnsupportedOperationException.class,
                    () -> backend.maxWithIndex(input, 1, true));
            assertTrue(indexedFailure.getMessage().contains("'maxWithIndex'"));
        } finally {
            if (previous == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previous);
        }
    }