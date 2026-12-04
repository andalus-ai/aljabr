package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
<<<<<<< HEAD
=======
import tech.kayys.aljabr.spi.model.ir.AssetCollection;
import tech.kayys.aljabr.spi.model.ir.AssetReference;
import tech.kayys.aljabr.spi.model.ir.ComponentCollection;
import tech.kayys.aljabr.spi.model.ir.ModelComponent;
import tech.kayys.aljabr.spi.model.ir.ModelComponentKind;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.ModelIdentity;
import tech.kayys.aljabr.spi.model.ir.MetadataValue;
<<<<<<< HEAD
=======
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SafetensorsTargetCapabilityTest {

    @Test
    void preservesTypedMetadataThroughSafetensorsMetadataEnvelope() {
        var model = new ModelDescriptor(
                ModelIdentity.of("typed-metadata"),
                "llama",
                "gguf",
                Map.of("general.architecture", "llama"),
                Map.of(),
                List.of()).withTypedMetadata(Map.of("general.alignment",
                        new MetadataValue.Scalar(MetadataValue.Kind.UINT32, 32L)));

        CompatibilityReport report = new SafetensorsTargetCapability().assess(model);

        assertEquals(CompatibilityReport.ConversionFidelity.FULL, report.fidelity());
        assertTrue(report.diagnostics().stream().noneMatch(d ->
<<<<<<< HEAD
                d.code().equals("GGUF_TYPED_METADATA_FLATTENED")));
    }
=======
                d.path().orElse("").equals("/extensions/gguf.metadata.general.alignment")));
    }

    @Test
    void plansSourceAndTypedMetadataEnvelopeRewritesExplicitly() {
        var model = new ModelDescriptor(
                ModelIdentity.of("metadata-plan"), "llama", "gguf",
                Map.of("general.architecture", "llama", "general.name", "demo"),
                Map.of(), List.of())
                .withTypedMetadata(Map.of("general.alignment",
                        new MetadataValue.Scalar(MetadataValue.Kind.UINT32, 32L)));

        var steps = new SafetensorsTargetCapability().planTransformations(model);

        assertTrue(steps.stream().anyMatch(step ->
                step.path().equals("/metadata/general.architecture")
                        && step.action() == tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE));
        assertTrue(steps.stream().anyMatch(step ->
                step.path().equals("/metadata/general.name")
                        && step.action() == tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE));
        assertTrue(steps.stream().anyMatch(step ->
                step.path().equals("/typedMetadata/general.alignment")
                        && step.action() == tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE));
    }

    @Test
    void classifiesF8E4M3AsLosslesslySupported() {
        var tensor = new TensorDescriptor("weight", "F8_E4M3", List.of(256L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("fp8-e4m3"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        CompatibilityReport report = new SafetensorsTargetCapability().assess(model);

        assertEquals(CompatibilityReport.ConversionFidelity.FULL, report.fidelity());
        assertTrue(report.diagnostics().stream().noneMatch(d ->
                d.code().equals("SAFETENSORS_DTYPE_UNSUPPORTED")
                        || d.code().equals("GGML_QUANTIZATION_DEQUANTIZED")));
    }

    @Test
    void plansAndPreservesGgufModelAndTensorExtensionsInSafetensorsEnvelope() {
        var tensor = new TensorDescriptor("weight", "F32", List.of(2L),
                "contiguous", null, null, Map.of("vendor.tensor", "tensor-value"));
        var model = new ModelDescriptor(
                ModelIdentity.of("gguf-opaque-extensions"),
                "llama",
                "gguf",
                Map.of("general.architecture", "llama"),
                Map.of("vendor.model", "model-value"),
                List.of(tensor));

        SafetensorsTargetCapability capability = new SafetensorsTargetCapability();
        CompatibilityReport report = capability.assess(model);
        var steps = capability.planTransformations(model);

        assertEquals(CompatibilityReport.ConversionFidelity.FULL, report.fidelity());
        assertTrue(steps.stream().anyMatch(step ->
                step.path().equals("/extensions/vendor.model")
                        && step.action() == tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE));
        assertTrue(steps.stream().anyMatch(step ->
                step.path().equals("/tensors/weight/extensions/vendor.tensor")
                        && step.action() == tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE));
    }

    @Test
    void reportsModelAndTensorStringExtensionsAsUntransferred() {
        var tensor = new TensorDescriptor("weight", "F32", List.of(2L),
                "contiguous", null, null, Map.of("vendor.attribute", "value"));
        var model = new ModelDescriptor(
                ModelIdentity.of("opaque-extensions"),
                "llama",
                "safetensors",
                Map.of("general.architecture", "llama"),
                Map.of("vendor.model.attribute", "model-value"),
                List.of(tensor));

        CompatibilityReport report = new SafetensorsTargetCapability().assess(model);

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, report.fidelity());
        assertTrue(report.diagnostics().stream().anyMatch(d ->
                d.path().orElse("").equals("/extensions/vendor.model.attribute")));
        assertTrue(report.diagnostics().stream().anyMatch(d ->
                d.path().orElse("").equals("/tensors/weight/extensions/vendor.attribute")));
    }

    @Test
    void classifiesAssetAndUnboundComponentEnvelopesAsFullyPreserved() {
        var model = new ModelDescriptor(
                ModelIdentity.of("model-layers"), "llama", "safetensors",
                Map.of(), Map.of(), List.of())
                .withAssetCollection(new AssetCollection(List.of(
                        AssetReference.of("tokenizer", "assets/tokenizer.json"))))
                .withComponentCollection(new ComponentCollection(List.of(
                        ModelComponent.of("tokenizer", ModelComponentKind.TOKENIZER))));

        assertEquals(CompatibilityReport.ConversionFidelity.FULL,
                new SafetensorsTargetCapability().assess(model).fidelity());
    }

    @Test
    void classifiesQ1_0AsPartialBecauseQuantizedStorageIsExpanded() {
        var tensor = new TensorDescriptor("weight", "Q1_0", List.of(128L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("q1_0"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                new SafetensorsTargetCapability().assess(model).fidelity());
    }

    @Test
    void classifiesIQ2XXSAsPartialBecauseQuantizedStorageIsExpanded() {
        var tensor = new TensorDescriptor("weight", "IQ2_XXS", List.of(256L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("iq2_xxs"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                new SafetensorsTargetCapability().assess(model).fidelity());
    }

    @Test
    void classifiesTQ1AsPartialBecauseQuantizedStorageIsExpanded() {
        var tensor = new TensorDescriptor("weight", "TQ1_0", List.of(256L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("tq1_0"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                new SafetensorsTargetCapability().assess(model).fidelity());
    }

    @Test
    void classifiesTQ2AsPartialBecauseQuantizedStorageIsExpanded() {
        var tensor = new TensorDescriptor("weight", "TQ2_0", List.of(256L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("tq2_0"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                new SafetensorsTargetCapability().assess(model).fidelity());
    }

    @Test
    void classifiesIQ1MAsPartialBecauseQuantizedStorageIsExpanded() {
        var tensor = new TensorDescriptor("weight", "IQ1_M", List.of(256L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("iq1_m"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                new SafetensorsTargetCapability().assess(model).fidelity());
    }

    @Test
    void classifiesIQ1SAsPartialBecauseQuantizedStorageIsExpanded() {
        var tensor = new TensorDescriptor("weight", "IQ1_S", List.of(256L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("iq1_s"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                new SafetensorsTargetCapability().assess(model).fidelity());
    }

    @Test
    void classifiesNVFP4AsPartialBecauseQuantizedStorageIsExpanded() {
        var tensor = new TensorDescriptor("weight", "NVFP4", List.of(64L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("nvfp4"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                new SafetensorsTargetCapability().assess(model).fidelity());
    }

    @Test
    void classifiesMXFP4AsPartialBecauseQuantizedStorageIsExpanded() {
        var tensor = new TensorDescriptor("weight", "MXFP4", List.of(32L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("mxfp4"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL,
                new SafetensorsTargetCapability().assess(model).fidelity());
    }

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    @Test
    void marksLegacyFlattenedGgufMetadataAsPartial() {
        var model = new ModelDescriptor(
                ModelIdentity.of("legacy-typed-metadata"),
                "llama",
                "gguf",
                Map.of("general.architecture", "llama"),
                Map.of("gguf.metadata.general.alignment", "32"),
                List.of());

        CompatibilityReport report = new SafetensorsTargetCapability().assess(model);

        assertEquals(CompatibilityReport.ConversionFidelity.PARTIAL, report.fidelity());
        assertTrue(report.diagnostics().stream().anyMatch(d ->
<<<<<<< HEAD
                d.code().equals("GGUF_TYPED_METADATA_FLATTENED")));
=======
                d.path().orElse("").equals("/extensions/gguf.metadata.general.alignment")));
    }


    @Test
    void rejectsUnknownDtypeInsteadOfTreatingItAsQuantized() {
        var tensor = new TensorDescriptor("weight", "F128", List.of(2L),
                "contiguous", null, null, Map.of());
        var model = new ModelDescriptor(ModelIdentity.of("unsupported-f128"), "llama", "gguf",
                Map.of("general.architecture", "llama"), Map.of(), List.of(tensor));

        CompatibilityReport report = new SafetensorsTargetCapability().assess(model);

        assertEquals(CompatibilityReport.ConversionFidelity.UNSUPPORTED, report.fidelity());
        assertTrue(report.diagnostics().stream().anyMatch(d ->
                d.code().equals("SAFETENSORS_DTYPE_UNSUPPORTED")
                        && d.severity() == CompatibilityReport.Severity.ERROR));
        assertTrue(report.diagnostics().stream().noneMatch(d ->
                d.code().equals("GGML_QUANTIZATION_DEQUANTIZED")));
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

}
