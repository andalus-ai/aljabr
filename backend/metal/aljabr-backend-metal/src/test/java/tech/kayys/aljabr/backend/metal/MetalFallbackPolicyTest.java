package tech.kayys.aljabr.backend.metal;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.DType;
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
    void whereUsesObservableCpuFallbackAndIsReportedAsDelegated() {
        String previous = System.getProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.kernel.force.cpu", "true");
        java.util.List<MetalExecutionEvent> events = new java.util.ArrayList<>();
        try (MetalComputeBackend backend = new MetalComputeBackend(
                    null, MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.ALLOW_CPU_FALLBACK, events::add);
                Tensor condition = TensorFactory.of(new byte[] {1, 0}, backend, DType.I8, 2);
                Tensor selected = TensorFactory.of(new float[] {10f, 20f}, backend, 2);
                Tensor otherwise = TensorFactory.of(new float[] {1f, 2f}, backend, 2);
                Tensor output = backend.where(condition, selected, otherwise)) {
            assertArrayEquals(new float[] {10f, 2f}, output.toFloatArray(), 0f);
            assertEquals(backend, output.backend());
            assertEquals(tech.kayys.aljabr.spi.provider.OperationSupport.DELEGATED,
                    backend.operationSupport("tensor.where", java.util.Map.of("dtype", "f32")).support());
            assertEquals(MetalExecutionEvent.ExecutionPath.CPU_FALLBACK, events.get(0).executionPath());
        } finally {
            if (previous == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previous);
        }
    }

    @Test
    @ResourceLock("system-properties")
    void strictPolicyRejectsWhereWithoutNativeKernel() {
        String previous = System.getProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.kernel.force.cpu", "true");
        try (MetalComputeBackend backend = new MetalComputeBackend(
                    null, MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.FAIL_IF_UNSUPPORTED);
                Tensor condition = TensorFactory.of(new byte[] {1}, backend, DType.I8, 1);
                Tensor selected = TensorFactory.of(new float[] {2f}, backend, 1);
                Tensor otherwise = TensorFactory.of(new float[] {3f}, backend, 1)) {
            assertThrows(UnsupportedOperationException.class,
                    () -> backend.where(condition, selected, otherwise));
            assertEquals(tech.kayys.aljabr.spi.provider.OperationSupport.UNSUPPORTED,
                    backend.operationSupport("tensor.where", java.util.Map.of("dtype", "f32")).support());
        } finally {
            if (previous == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previous);
        }
    }

    @Test
    @ResourceLock("system-properties")
    void nativeWhereUsesMetalForContiguousF32AndBinaryI8Inputs() {
        String previousCpu = System.getProperty("aljabr.kernel.force.cpu");
        String previousKernels = System.getProperty("aljabr.metal.enable_elementwise_kernels");
        System.clearProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.metal.enable_elementwise_kernels", "true");
        java.util.List<MetalExecutionEvent> events = new java.util.ArrayList<>();
        try (MetalComputeBackend backend = new MetalComputeBackend(
                    null, MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.FAIL_IF_UNSUPPORTED, events::add)) {
            org.junit.jupiter.api.Assumptions.assumeTrue(
                    backend.deviceType() == tech.kayys.aljabr.core.tensor.DeviceType.METAL,
                    "Native Metal device is required for this test");
            try (Tensor condition = TensorFactory.of(new byte[] {1, 0, 1, 0}, backend, DType.I8, 4);
                    Tensor selected = TensorFactory.of(new float[] {10f, 20f, 30f, 40f}, backend, 4);
                    Tensor otherwise = TensorFactory.of(new float[] {1f, 2f, 3f, 4f}, backend, 4);
                    Tensor output = backend.where(condition, selected, otherwise)) {
                assertArrayEquals(new float[] {10f, 2f, 30f, 4f}, output.toFloatArray(), 0f);
                assertEquals(backend, output.backend());
                assertEquals(MetalExecutionEvent.ExecutionPath.METAL_NATIVE, events.get(0).executionPath());
                assertEquals(tech.kayys.aljabr.spi.provider.OperationSupport.NATIVE,
                        backend.operationSupport("tensor.where",
                                java.util.Map.of("dtype", "f32", "maskDtype", "i8")).support());
            }
        } finally {
            if (previousCpu == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previousCpu);
            if (previousKernels == null) System.clearProperty("aljabr.metal.enable_elementwise_kernels");
            else System.setProperty("aljabr.metal.enable_elementwise_kernels", previousKernels);
        }
    }

    @Test
    @ResourceLock("system-properties")
    void nativeWhereSupportsThreeWayBroadcasting() {
        String previousCpu = System.getProperty("aljabr.kernel.force.cpu");
        String previousKernels = System.getProperty("aljabr.metal.enable_elementwise_kernels");
        System.clearProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.metal.enable_elementwise_kernels", "true");
        java.util.List<MetalExecutionEvent> events = new java.util.ArrayList<>();
        try (MetalComputeBackend backend = new MetalComputeBackend(
                    null, MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.FAIL_IF_UNSUPPORTED, events::add)) {
            org.junit.jupiter.api.Assumptions.assumeTrue(
                    backend.deviceType() == tech.kayys.aljabr.core.tensor.DeviceType.METAL,
                    "Native Metal device is required for this test");
            try (Tensor condition = TensorFactory.of(new byte[] {1, 0}, backend, DType.I8, 2, 1);
                    Tensor selected = TensorFactory.of(new float[] {10f, 20f, 30f}, backend, 1, 3);
                    Tensor otherwise = TensorFactory.of(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, backend, 2, 3);
                    Tensor output = backend.where(condition, selected, otherwise)) {
                assertEquals(new tech.kayys.aljabr.core.tensor.Shape(2, 3), output.shape());
                assertArrayEquals(new float[] {10f, 20f, 30f, 4f, 5f, 6f}, output.toFloatArray(), 0f);
                assertEquals(backend, output.backend());
                assertEquals(MetalExecutionEvent.ExecutionPath.METAL_NATIVE, events.get(0).executionPath());
            }
        } finally {
            if (previousCpu == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previousCpu);
            if (previousKernels == null) System.clearProperty("aljabr.metal.enable_elementwise_kernels");
            else System.setProperty("aljabr.metal.enable_elementwise_kernels", previousKernels);
        }
    }

    @Test
    @ResourceLock("system-properties")
    void nativeWhereReadsTransposedAndOffsetBroadcastViews() {
        String previousCpu = System.getProperty("aljabr.kernel.force.cpu");
        String previousKernels = System.getProperty("aljabr.metal.enable_elementwise_kernels");
        System.clearProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.metal.enable_elementwise_kernels", "true");
        java.util.List<MetalExecutionEvent> events = new java.util.ArrayList<>();
        try (MetalComputeBackend backend = new MetalComputeBackend(
                    null, MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.FAIL_IF_UNSUPPORTED, events::add)) {
            org.junit.jupiter.api.Assumptions.assumeTrue(
                    backend.deviceType() == tech.kayys.aljabr.core.tensor.DeviceType.METAL,
                    "Native Metal device is required for this test");
            try (Tensor condition = TensorFactory.of(new byte[] {1, 0, 1}, backend, DType.I8, 3, 1);
                    Tensor selectedBase = TensorFactory.of(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, backend, 2, 3);
                    Tensor otherwiseBase = TensorFactory.of(
                            new float[] {10f, 11f, 12f, 20f, 21f, 22f, 30f, 31f, 32f}, backend, 3, 3)) {
                selectedBase.storage().retain();
                otherwiseBase.storage().retain();
                try (Tensor selected = new tech.kayys.aljabr.core.tensor.DefaultTensor(
                                new tech.kayys.aljabr.core.tensor.Shape(3, 2),
                                DType.F32,
                                backend.deviceType(),
                                selectedBase.storage(),
                                backend,
                                new tech.kayys.aljabr.core.tensor.TensorLayout(
                                        new tech.kayys.aljabr.core.tensor.Shape(3, 2),
                                        new long[] {1, 3},
                                        0));
                        Tensor otherwise = new tech.kayys.aljabr.core.tensor.DefaultTensor(
                                new tech.kayys.aljabr.core.tensor.Shape(3, 2),
                                DType.F32,
                                backend.deviceType(),
                                otherwiseBase.storage(),
                                backend,
                                new tech.kayys.aljabr.core.tensor.TensorLayout(
                                        new tech.kayys.aljabr.core.tensor.Shape(3, 2),
                                        new long[] {3, 1},
                                        1));
                        Tensor output = backend.where(condition, selected, otherwise)) {
                    assertEquals(new tech.kayys.aljabr.core.tensor.Shape(3, 2), output.shape());
                    assertArrayEquals(new float[] {1f, 4f, 21f, 22f, 3f, 6f}, output.toFloatArray(), 0f);
                    assertEquals(backend, output.backend());
                    assertEquals(MetalExecutionEvent.ExecutionPath.METAL_NATIVE, events.get(0).executionPath());
                }
            }
        } finally {
            if (previousCpu == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previousCpu);
            if (previousKernels == null) System.clearProperty("aljabr.metal.enable_elementwise_kernels");
            else System.setProperty("aljabr.metal.enable_elementwise_kernels", previousKernels);
        }
    }

    @Test
    @ResourceLock("system-properties")
    void nativeWhereSupportsScalarTensors() {
        String previousCpu = System.getProperty("aljabr.kernel.force.cpu");
        String previousKernels = System.getProperty("aljabr.metal.enable_elementwise_kernels");
        System.clearProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.metal.enable_elementwise_kernels", "true");
        java.util.List<MetalExecutionEvent> events = new java.util.ArrayList<>();
        try (MetalComputeBackend backend = new MetalComputeBackend(
                    null, MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.FAIL_IF_UNSUPPORTED, events::add)) {
            org.junit.jupiter.api.Assumptions.assumeTrue(
                    backend.deviceType() == tech.kayys.aljabr.core.tensor.DeviceType.METAL,
                    "Native Metal device is required for this test");
            try (Tensor condition = TensorFactory.of(new byte[] {1}, backend, DType.I8);
                    Tensor selected = TensorFactory.of(new float[] {7f}, backend);
                    Tensor otherwise = TensorFactory.of(new float[] {3f}, backend);
                    Tensor output = backend.where(condition, selected, otherwise)) {
                assertEquals(0, output.shape().rank());
                assertArrayEquals(new float[] {7f}, output.toFloatArray(), 0f);
                assertEquals(backend, output.backend());
                assertEquals(MetalExecutionEvent.ExecutionPath.METAL_NATIVE, events.get(0).executionPath());
            }
        } finally {
            if (previousCpu == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previousCpu);
            if (previousKernels == null) System.clearProperty("aljabr.metal.enable_elementwise_kernels");
            else System.setProperty("aljabr.metal.enable_elementwise_kernels", previousKernels);
        }
    }

    @Test
    @ResourceLock("system-properties")
    void nativeWhereRejectsNonBinaryMaskValues() {
        String previousCpu = System.getProperty("aljabr.kernel.force.cpu");
        String previousKernels = System.getProperty("aljabr.metal.enable_elementwise_kernels");
        System.clearProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.metal.enable_elementwise_kernels", "true");
        try (MetalComputeBackend backend = new MetalComputeBackend(
                    null, MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                    MetalFallbackPolicy.FAIL_IF_UNSUPPORTED)) {
            org.junit.jupiter.api.Assumptions.assumeTrue(
                    backend.deviceType() == tech.kayys.aljabr.core.tensor.DeviceType.METAL,
                    "Native Metal device is required for this test");
            try (Tensor condition = TensorFactory.of(new byte[] {1, 2}, backend, DType.I8, 2);
                    Tensor selected = TensorFactory.of(new float[] {10f, 20f}, backend, 2);
                    Tensor otherwise = TensorFactory.of(new float[] {1f, 2f}, backend, 2)) {
                assertThrows(IllegalArgumentException.class,
                        () -> backend.where(condition, selected, otherwise));
            }
        } finally {
            if (previousCpu == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previousCpu);
            if (previousKernels == null) System.clearProperty("aljabr.metal.enable_elementwise_kernels");
            else System.setProperty("aljabr.metal.enable_elementwise_kernels", previousKernels);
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


    @Test
    @ResourceLock("system-properties")
    void cpuAttentionFallbackDoesNotCloseCallerOwnedCpuInputs() {
        String previous = System.getProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.kernel.force.cpu", "true");
        try (MetalComputeBackend backend = new MetalComputeBackend();
                Tensor query = TensorFactory.of(
                        new float[] {1f, 0f, 0f, 1f}, new tech.kayys.aljabr.backend.cpu.CpuBackend(), 1, 1, 2, 2);
                Tensor key = TensorFactory.of(
                        new float[] {1f, 0f, 0f, 1f}, new tech.kayys.aljabr.backend.cpu.CpuBackend(), 1, 1, 2, 2);
                Tensor value = TensorFactory.of(
                        new float[] {2f, 3f, 5f, 7f}, new tech.kayys.aljabr.backend.cpu.CpuBackend(), 1, 1, 2, 2);
                Tensor output = backend.attention(query, key, value, null, false)) {
            assertArrayEquals(new float[] {2f, 3f, 5f, 7f}, query.toFloatArray(), 0f);
            assertArrayEquals(new float[] {2f, 3f, 5f, 7f}, value.toFloatArray(), 0f);
            assertEquals(new tech.kayys.aljabr.core.tensor.Shape(1, 1, 2, 2), output.shape());
        } finally {
            if (previous == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previous);
        }
    }
}
