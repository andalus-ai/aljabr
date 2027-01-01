package tech.kayys.aljabr.backend.metal;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;
import tech.kayys.aljabr.backend.testkit.NumericalParityBackendContract;
import tech.kayys.aljabr.core.tensor.DeviceType;

class MetalNumericalParityContractTest {

    @Test
    @ResourceLock("system-properties")
    void nativeMetalOperatorsMatchDoubleScalarReference() {
        String previousKernels = System.getProperty("aljabr.metal.enable_elementwise_kernels");
        String previousCpu = System.getProperty("aljabr.kernel.force.cpu");
        System.clearProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.metal.enable_elementwise_kernels", "true");
        List<MetalExecutionEvent> events = new ArrayList<>();
        try (MetalComputeBackend backend = new MetalComputeBackend(
                null,
                MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                MetalFallbackPolicy.ALLOW_CPU_FALLBACK,
                events::add)) {
            Assumptions.assumeTrue(backend.deviceType() == DeviceType.METAL,
                    "Native Metal device is required for this parity test");
            NumericalParityBackendContract.assertCoreOperatorsMatchScalarDoubleReference(
                    backend,
                    5.0e-4f,
                    5.0e-5f,
                    5.0e-4f,
                    5.0e-4f);

            Set<String> nativeOps = events.stream()
                    .filter(event -> event.executionPath() == MetalExecutionEvent.ExecutionPath.METAL_NATIVE)
                    .map(MetalExecutionEvent::operation)
                    .collect(Collectors.toSet());

            for (String op : List.of("matmul", "softmax", "silu", "gelu", "rmsNorm", "layerNorm")) {
                assertTrue(nativeOps.contains(op),
                        "Expected Metal native execution for '" + op + "', observed native ops=" + nativeOps);
            }
        } finally {
            if (previousCpu == null) System.clearProperty("aljabr.kernel.force.cpu");
            else System.setProperty("aljabr.kernel.force.cpu", previousCpu);
            if (previousKernels == null) System.clearProperty("aljabr.metal.enable_elementwise_kernels");
            else System.setProperty("aljabr.metal.enable_elementwise_kernels", previousKernels);
        }
    }
}
