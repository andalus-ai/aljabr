package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ModelConversionPlanners;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.ModelIdentity;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BuiltInCapabilityDiscoveryTest {

    @Test
    void discoversBuiltInTargetFormatCapabilities() {
        var planner = ModelConversionPlanners.discover();

        assertTrue(planner.supportsTarget("gguf"));
        assertTrue(planner.supportsTarget("safetensors"));
    }

    @Test
    void centralPlannerUsesPathAwareSharedFidelityAssessmentForGenericSource() {
        var planner = ModelConversionPlanners.discover();
        var tensor = new TensorDescriptor("weight", "F32", List.of(2L),
                "contiguous", null, null, Map.of("vendor.scale", "0.5"));
        var model = new ModelDescriptor(ModelIdentity.of("planner-fixture"), "llama", "onnx",
                Map.of(), Map.of("vendor.model", "opaque"), List.of(tensor));

        var safetensors = planner.plan(model, "safetensors");
        var gguf = planner.plan(model, "gguf");

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                safetensors.compatibility().fidelity());
        assertEquals(Set.of("/extensions/vendor.model", "/tensors/weight/extensions/vendor.scale"),
                safetensors.compatibility().diagnostics().stream()
                        .map(diagnostic -> diagnostic.path().orElseThrow())
                        .collect(java.util.stream.Collectors.toSet()));
        assertEquals(CompatibilityReport.ConversionFidelity.FULL, gguf.compatibility().fidelity());
    }
    @Test
    void documentsOnlyRoutesBackedByBuiltInReadersAndExecutors() {
        var readers = tech.kayys.aljabr.spi.model.ir.ModelDescriptorReaders.discover();
        var executors = tech.kayys.aljabr.spi.model.ir.ModelConversionExecutors.discover();
        var sourceFormats = readers.stream()
                .flatMap(reader -> reader.formats().stream())
                .map(format -> format.toLowerCase(java.util.Locale.ROOT))
                .collect(java.util.stream.Collectors.toSet());

        assertEquals(Set.of("gguf", "safetensors", "onnx"), sourceFormats);

        var routes = new java.util.HashSet<String>();
        for (String source : sourceFormats) {
            for (String target : Set.of("gguf", "safetensors")) {
                if (tech.kayys.aljabr.spi.model.ir.ModelConversionExecutors
                        .find(executors, source, target).isPresent()) {
                    routes.add(source + " -> " + target);
                }
            }
        }

        assertEquals(Set.of(
                "safetensors -> gguf",
                "gguf -> gguf",
                "onnx -> gguf",
                "safetensors -> safetensors",
                "gguf -> safetensors"), routes);
        assertTrue(tech.kayys.aljabr.spi.model.ir.ModelConversionExecutors
                .find(executors, "onnx", "safetensors").isEmpty(),
                "An ONNX descriptor reader alone must not imply a runnable conversion route");
        assertTrue(tech.kayys.aljabr.spi.model.ir.ModelConversionExecutors
                .find(executors, "onnx", "gguf").isPresent(),
                "Built-in ONNX to GGUF conversion executor should be discoverable");
    }

}
