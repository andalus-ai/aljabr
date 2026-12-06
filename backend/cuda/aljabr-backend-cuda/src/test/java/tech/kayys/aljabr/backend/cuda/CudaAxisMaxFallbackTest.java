package tech.kayys.aljabr.backend.cuda;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.backend.testkit.AxisMaxBackendContract;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class CudaAxisMaxFallbackTest {

    @Test
    @ResourceLock("system-properties")
    void axisMaximumAndIndexedWinnersDelegateToCpuFallback() {
        String previous = System.getProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.kernel.force.cpu", "true");
        try {
            CUDABackend backend = new CUDABackend();
            AxisMaxBackendContract.assertAxisMaxContract(
                    backend, AxisMaxBackendContract.ResultOwnership.CPU_FALLBACK);
            try (Tensor input = TensorFactory.of(
                        new float[] { 1f, 7f, 7f, 4f, 2f, 6f }, backend, 2, 3);
                    Tensor maxima = backend.max(input, 1, true)) {
                assertInstanceOf(CpuBackend.class, maxima.backend());
                assertArrayEquals(new float[] { 7f, 6f }, maxima.toFloatArray(), 0f);

                ComputeBackend.AxisMaxReductionResult indexed =
                        backend.maxWithIndex(input, 1, true);
                try (Tensor indexedValues = indexed.values()) {
                    assertInstanceOf(CpuBackend.class, indexedValues.backend());
                    assertArrayEquals(new float[] { 7f, 6f }, indexedValues.toFloatArray(), 0f);
                    assertArrayEquals(new long[] { 1L, 5L }, indexed.winningIndices());
                }
            }
        } finally {
            if (previous == null) {
                System.clearProperty("aljabr.kernel.force.cpu");
            } else {
                System.setProperty("aljabr.kernel.force.cpu", previous);
            }
        }
    }
}
