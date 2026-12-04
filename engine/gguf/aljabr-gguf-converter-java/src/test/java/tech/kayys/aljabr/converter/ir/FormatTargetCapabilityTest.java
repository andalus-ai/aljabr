package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
<<<<<<< HEAD
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.ModelIdentity;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;
=======
import tech.kayys.aljabr.spi.model.ir.AssetCollection;
import tech.kayys.aljabr.spi.model.ir.AssetReference;
import tech.kayys.aljabr.spi.model.ir.ComponentCollection;
import tech.kayys.aljabr.spi.model.ir.ModelComponent;
import tech.kayys.aljabr.spi.model.ir.ModelComponentKind;
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.ModelIdentity;
import tech.kayys.aljabr.spi.model.ir.GraphCollection;
import tech.kayys.aljabr.spi.model.ir.GraphDescriptor;
import tech.kayys.aljabr.spi.model.ir.GraphSignature;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;
import tech.kayys.aljabr.spi.model.ir.TransformationStep;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
<<<<<<< HEAD
=======
import static org.junit.jupiter.api.Assertions.assertTrue;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

class FormatTargetCapabilityTest {

    @Test
    void ggufAcceptsRepresentableFloatingPointTensor() {
        var report = new GgufTargetCapability().assess(model("llama", "safetensors",
                tensor("weight", "F16", List.of(2L, 4L))));

        assertEquals(CompatibilityReport.ConversionFidelity.FULL, report.fidelity());
    }

    @Test
    void ggufRejectsQuantizedTensorWithInvalidBlockElementCount() {
        var report = new GgufTargetCapability().assess(model("llama", "safetensors",
                tensor("weight", "IQ4_NL", List.of(15L, 15L))));

        assertEquals(CompatibilityReport.ConversionFidelity.UNSUPPORTED, report.fidelity());
        assertEquals("GGUF_QUANTIZATION_BLOCK_MISMATCH", report.diagnostics().getFirst().code());
<<<<<<< HEAD
=======
        assertEquals("/tensors/weight/shape", report.diagnostics().getFirst().path().orElseThrow());
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    @Test
    void ggufRejectsDtypeWithoutGgmlStorageType() {
        var report = new GgufTargetCapability().assess(model("llama", "safetensors",
                tensor("weight", "F8_E4M3", List.of(32L))));

        assertEquals(CompatibilityReport.ConversionFidelity.UNSUPPORTED, report.fidelity());
        assertEquals("GGUF_DTYPE_UNSUPPORTED", report.diagnostics().getFirst().code());
<<<<<<< HEAD
=======
        assertEquals("/tensors/weight/dataType", report.diagnostics().getFirst().path().orElseThrow());
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    @Test
    void safetensorsClassifiesSupportedGgmlBlockTypesAsPartialDequantization() {
        var report = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("weight", "Q4_K", List.of(256L))));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, report.fidelity());
        assertEquals("GGML_QUANTIZATION_DEQUANTIZED", report.diagnostics().getFirst().code());
    }

    @Test
    void safetensorsAcceptsNativeScalarTypes() {
        var report = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("weight", "BF16", List.of(4L, 8L))));

        assertEquals(CompatibilityReport.ConversionFidelity.FULL, report.fidelity());
    }

    @Test
    void q4AndQ5VariantsAndQ8ZeroAreSupportedWithExplicitLossyDequantization() {
        var q4 = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q4", "Q4_0", List.of(32L))));
        var q4_1 = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q4_1", "Q4_1", List.of(32L))));
        var q5_0 = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q5_0", "Q5_0", List.of(32L))));
        var q5_1 = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q5_1", "Q5_1", List.of(32L))));
        var q6 = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q6", "Q6_K", List.of(256L))));
<<<<<<< HEAD
=======
        var q2_0 = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q2_0", "Q2_0", List.of(64L))));
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        var q2 = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q2", "Q2_K", List.of(256L))));
        var q3 = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q3", "Q3_K", List.of(256L))));
        var q4k = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q4k", "Q4_K", List.of(256L))));
        var q5k = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q5k", "Q5_K", List.of(256L))));
        var q8 = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("q8", "Q8_0", List.of(32L))));
<<<<<<< HEAD
=======
        var iq2s = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("iq2s", "IQ2_S", List.of(256L))));
        var iq3xxs = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("iq3xxs", "IQ3_XXS", List.of(256L))));
        var iq3s = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("iq3s", "IQ3_S", List.of(256L))));
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        var iq4nl = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("iq4nl", "IQ4_NL", List.of(32L))));
        var iq4xs = new SafetensorsTargetCapability().assess(model("llama", "gguf",
                tensor("iq4xs", "IQ4_XS", List.of(256L))));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q4.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q4_1.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q5_0.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q5_1.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q6.fidelity());
<<<<<<< HEAD
=======
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q2_0.fidelity());
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q2.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q3.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q4k.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q5k.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, q8.fidelity());
<<<<<<< HEAD
=======
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, iq2s.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, iq3xxs.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, iq3s.fidelity());
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, iq4nl.fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, iq4xs.fidelity());
        assertEquals("GGML_QUANTIZATION_DEQUANTIZED", q4.diagnostics().getFirst().code());
    }

    @Test
<<<<<<< HEAD
    void opaqueExtensionsArePreservedInSafetensorsFileMetadata() {
=======
    void opaqueExtensionsAreReportedAsUntransferredBySafetensors() {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        var source = new ModelDescriptor(
                ModelIdentity.of("test"), "llama", "gguf", Map.of(),
                Map.of("gguf.metadata.json", "{\"custom\":true}"),
                List.of(tensor("weight", "F32", List.of(2L))));

        var report = new SafetensorsTargetCapability().assess(source);

<<<<<<< HEAD
        assertEquals(CompatibilityReport.ConversionFidelity.FULL, report.fidelity());
=======
        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, report.fidelity());
        assertEquals("/extensions/gguf.metadata.json", report.diagnostics().getFirst().path().orElseThrow());
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    @Test
    void nonGgufOpaqueExtensionsRemainPartialWhenNotMappedByExecutor() {
        var source = new ModelDescriptor(ModelIdentity.of("test"), "llama", "safetensors",
                Map.of(), Map.of("vendor.extra", "value"), List.of(tensor("weight", "F32", List.of(2L))));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                new SafetensorsTargetCapability().assess(source).fidelity());
    }

<<<<<<< HEAD
=======
    @Test
    void ggufClassifiesAssetAndUnboundComponentEnvelopesAsFullyPreserved() {
        var source = new ModelDescriptor(ModelIdentity.of("model-layers"), "llama", "safetensors",
                Map.of(), Map.of(), List.of())
                .withAssetCollection(new AssetCollection(List.of(
                        AssetReference.of("tokenizer", "assets/tokenizer.json"))))
                .withComponentCollection(new ComponentCollection(List.of(
                        ModelComponent.of("tokenizer", ModelComponentKind.TOKENIZER))));

        assertEquals(CompatibilityReport.ConversionFidelity.FULL,
                new GgufTargetCapability().assess(source).fidelity());
    }


    @Test
    void graphEnvelopeIsRecognizedByBothTargetFormatProviders() {
        var source = new ModelDescriptor(ModelIdentity.of("graph-model"), "llama", "safetensors",
                Map.of(), Map.of(), List.of())
                .withGraphCollection(new GraphCollection(List.of(
                        GraphDescriptor.of("encoder", List.of(), List.of(), GraphSignature.empty()))));

        assertEquals(CompatibilityReport.ConversionFidelity.FULL,
                new GgufTargetCapability().assess(source).fidelity());
        assertEquals(CompatibilityReport.ConversionFidelity.FULL,
                new SafetensorsTargetCapability().assess(source).fidelity());
    }


    @Test
    void safetensorsPlanDescribesGgufDequantizationAndShapeRewrite() {
        var source = model("llama", "gguf", tensor("weight", "Q4_K", List.of(2L, 256L)));

        var steps = new SafetensorsTargetCapability().planTransformations(source);

        assertTrue(steps.stream().anyMatch(step ->
                step.action() == TransformationStep.Action.DEQUANTIZE
                        && step.path().equals("/tensors/weight/dataType")
                        && step.sourceRepresentation().equals("Q4_K")
                        && step.targetRepresentation().equals("F32")));
        assertTrue(steps.stream().anyMatch(step ->
                step.action() == TransformationStep.Action.REWRITE
                        && step.path().equals("/tensors/weight/shape")
                        && step.sourceRepresentation().equals("[2, 256]")
                        && step.targetRepresentation().equals("[256, 2]")));
    }

    @Test
    void safetensorsPlanDescribesOpaqueExtensionOmissions() {
        var source = new ModelDescriptor(ModelIdentity.of("test"), "llama", "safetensors",
                Map.of(), Map.of("vendor.extra", "value"), List.of(tensor("weight", "F32", List.of(2L))));

        var steps = new SafetensorsTargetCapability().planTransformations(source);

        assertTrue(steps.stream().anyMatch(step ->
                step.action() == TransformationStep.Action.OMIT
                        && step.path().equals("/extensions/vendor.extra")));
    }


    @Test
    void safetensorsPlanDescribesGgufOpaqueExtensionsAsMetadataRewrites() {
        var source = new ModelDescriptor(ModelIdentity.of("test"), "llama", "gguf",
                Map.of(), Map.of("vendor.extra", "value"), List.of(tensor("weight", "F32", List.of(2L))));

        var steps = new SafetensorsTargetCapability().planTransformations(source);

        assertTrue(steps.stream().anyMatch(step ->
                step.action() == TransformationStep.Action.REWRITE
                        && step.path().equals("/extensions/vendor.extra")
                        && step.targetRepresentation().equals("Safetensors namespaced metadata envelope")));
    }

    @Test
    void ggufPlanDescribesScalarShapeRewrite() {
        var source = model("llama", "safetensors", tensor("scalar", "F32", List.of()));

        var steps = new GgufTargetCapability().planTransformations(source);

        assertTrue(steps.stream().anyMatch(step ->
                step.action() == TransformationStep.Action.REWRITE
                        && step.path().equals("/tensors/scalar/shape")
                        && step.sourceRepresentation().equals("[]")
                        && step.targetRepresentation().equals("[1]")));
    }

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    private static ModelDescriptor model(String architecture, String format, TensorDescriptor tensor) {
        return new ModelDescriptor(ModelIdentity.of("test"), architecture, format,
                Map.of(), Map.of(), List.of(tensor));
    }

    private static TensorDescriptor tensor(String name, String dtype, List<Long> shape) {
        return new TensorDescriptor(name, dtype, shape, "unknown", null, null);
    }
}
