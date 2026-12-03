package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.ModelIdentity;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class GgufTargetCapabilityTest {

    private final GgufTargetCapability capability = new GgufTargetCapability();

    @Test
    void rejectsRankAboveGgufMaximumDuringPreflight() {
        var report = capability.assess(model(tensor("weight", "F32",
                List.of(1L, 1L, 1L, 1L, 1L), null)));

        assertEquals(tech.kayys.aljabr.spi.model.ir.CompatibilityReport.ConversionFidelity.UNSUPPORTED,
                report.fidelity());
        assertTrue(report.diagnostics().stream()
                .anyMatch(diagnostic -> diagnostic.code().equals("GGUF_SHAPE_INVALID")));
    }

    @Test
    void rejectsNonPositiveDimensionsDuringPreflight() {
        var report = capability.assess(model(tensor("weight", "F32", List.of(2L, 0L), null)));

        assertEquals(tech.kayys.aljabr.spi.model.ir.CompatibilityReport.ConversionFidelity.UNSUPPORTED,
                report.fidelity());
        assertTrue(report.diagnostics().stream()
                .anyMatch(diagnostic -> diagnostic.code().equals("GGUF_SHAPE_INVALID")));
    }

    @Test
    void rejectsPayloadLengthMismatchBeforeExecutorRuns() {
        var payload = new tech.kayys.aljabr.spi.model.ir.PayloadReference(
                java.net.URI.create("file:/tmp/weights.safetensors"), "weights", 0L, 4L,
                tech.kayys.aljabr.spi.model.ir.PayloadReference.OffsetBasis.CONTAINER);
        var report = capability.assess(model(tensor("weight", "F32", List.of(2L), payload)));

        assertEquals(tech.kayys.aljabr.spi.model.ir.CompatibilityReport.ConversionFidelity.UNSUPPORTED,
                report.fidelity());
        assertTrue(report.diagnostics().stream()
                .anyMatch(diagnostic -> diagnostic.code().equals("GGUF_PAYLOAD_LENGTH_MISMATCH")));
    }

    @Test
    void acceptsScalarAndCorrectlySizedPayload() {
        var payload = new tech.kayys.aljabr.spi.model.ir.PayloadReference(
                java.net.URI.create("file:/tmp/weights.safetensors"), "weights", 0L, 4L,
                tech.kayys.aljabr.spi.model.ir.PayloadReference.OffsetBasis.CONTAINER);
        var report = capability.assess(model(tensor("scalar", "F32", List.of(), payload)));

        assertNotEquals(tech.kayys.aljabr.spi.model.ir.CompatibilityReport.ConversionFidelity.UNSUPPORTED,
                report.fidelity());
        assertFalse(report.diagnostics().stream()
                .anyMatch(diagnostic -> diagnostic.code().startsWith("GGUF_")));
    }

    @Test
    void rejectsNonLoadableGgmlLayoutVariantsDuringPreflight() {
        var report = capability.assess(model(tensor("weight", "Q4_0_4_4", List.of(32L), null)));

        assertEquals(tech.kayys.aljabr.spi.model.ir.CompatibilityReport.ConversionFidelity.UNSUPPORTED,
                report.fidelity());
        assertTrue(report.diagnostics().stream()
                .anyMatch(diagnostic -> diagnostic.code().equals("GGUF_DTYPE_UNSUPPORTED")));
        assertTrue(capability.planTransformations(model(
                tensor("weight", "Q4_0_4_4", List.of(32L), null))).isEmpty());
    }

    private static TensorDescriptor tensor(String name, String dtype, List<Long> shape,
                                           tech.kayys.aljabr.spi.model.ir.PayloadReference payload) {
        return new TensorDescriptor(name, dtype, shape, "unknown", null, payload);
    }

    private static ModelDescriptor model(TensorDescriptor tensor) {
        return new ModelDescriptor(ModelIdentity.of("capability-test"), "test", "safetensors",
                Map.of(), Map.of(), List.of(tensor));
    }
}
