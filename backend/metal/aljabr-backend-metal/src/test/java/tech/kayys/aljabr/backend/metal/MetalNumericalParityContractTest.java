package tech.kayys.aljabr.backend.metal;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.testkit.NumericalParityBackendContract;
import tech.kayys.aljabr.core.tensor.DeviceType;

class MetalNumericalParityContractTest {

    @Test
    void nativeMetalOperatorsMatchDoubleScalarReference() {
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
            assertTrue(events.stream()
                            .anyMatch(event -> event.executionPath() == MetalExecutionEvent.ExecutionPath.METAL_NATIVE),
                    "Expected at least one native Metal execution event during parity suite");
        }
    }
}
