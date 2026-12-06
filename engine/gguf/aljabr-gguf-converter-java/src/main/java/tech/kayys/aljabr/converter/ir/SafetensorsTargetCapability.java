package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.TargetFormatCapability;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;
<<<<<<< HEAD
=======
import tech.kayys.aljabr.spi.model.ir.TransformationStep;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
<<<<<<< HEAD
import java.util.Set;
=======
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

/**
 * Metadata-only compatibility assessment for writing AMIR tensors as
 * Safetensors. Quantized GGML block encodings are not silently treated as
 * ordinary scalar dtypes.
 */
public final class SafetensorsTargetCapability implements TargetFormatCapability {

<<<<<<< HEAD
    private static final Set<String> SUPPORTED = Set.of(
            "BF16", "F16", "F32", "F64", "F8_E4M3", "F8_E5M2",
            "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL");

<<<<<<< HEAD
=======
    private static final Set<String> GGML_QUANTIZED = Set.of(
            "Q1_0", "MXFP4", "NVFP4", "TQ1_0", "TQ2_0", "IQ1_M", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS",
            "IQ4_NL", "IQ4_XS", "Q2_0", "Q2_K", "Q3_K", "Q4_K",
            "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0");

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
=======
>>>>>>> 38d5e6f0c461a09acd2df1133ca9f91924be173b
    @Override
    public String targetFormat() {
        return "safetensors";
    }

    @Override
    public CompatibilityReport assess(ModelDescriptor source) {
<<<<<<< HEAD
        List<CompatibilityReport.Diagnostic> diagnostics = new ArrayList<>();
        boolean partial = false;

        for (TensorDescriptor tensor : source.tensors()) {
            String type = tensor.dataType().toUpperCase(Locale.ROOT);
            if (Set.of("IQ4_NL", "IQ4_XS", "Q2_K", "Q3_K", "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0").contains(type)) {
=======
        AmirFormatCapabilities profile = "gguf".equalsIgnoreCase(source.sourceFormat())
                ? AmirFormatCapabilities.safetensorsFromGguf() : AmirFormatCapabilities.safetensors();
        List<CompatibilityReport.Diagnostic> diagnostics = new ArrayList<>(
                new AmirFidelityEvaluator().evaluate(source, profile).diagnostics());

        if ("gguf".equalsIgnoreCase(source.sourceFormat())) {
            source.extensions().keySet().stream()
                    .filter(key -> key.startsWith("gguf.metadata."))
                    .forEach(key -> diagnostics.add(new CompatibilityReport.Diagnostic(
                            CompatibilityReport.Severity.WARNING,
                            "LEGACY_FLATTENED_GGUF_METADATA",
                            "Legacy flattened GGUF metadata is retained as an opaque string; its original typed value is unavailable.",
                            "/extensions/" + pointerSegment(key))));
        }

        for (TensorDescriptor tensor : source.tensors()) {
            String type = tensor.dataType().toUpperCase(Locale.ROOT);
            String path = "/tensors/" + pointerSegment(tensor.name()) + "/dataType";
            if (SafetensorsTensorEncodingRegistry.isDequantized(type)) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
                diagnostics.add(new CompatibilityReport.Diagnostic(
                        CompatibilityReport.Severity.WARNING,
                        "GGML_QUANTIZATION_DEQUANTIZED",
                        "Tensor '" + tensor.name() + "' will be dequantized to F32; quantized storage "
<<<<<<< HEAD
                                + "and exact quantized values are not preserved."));
                partial = true;
            } else if (!SUPPORTED.contains(type)) {
=======
                                + "and exact quantized values are not preserved.",
                        path));
            } else if (!SafetensorsTensorEncodingRegistry.supports(type)) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
                diagnostics.add(new CompatibilityReport.Diagnostic(
                        CompatibilityReport.Severity.ERROR,
                        "SAFETENSORS_DTYPE_UNSUPPORTED",
                        "Tensor '" + tensor.name() + "' uses '" + tensor.dataType()
<<<<<<< HEAD
                                + "'. No verified Safetensors conversion decoder is available."));
            }
        }

        boolean hasFlattenedLegacyMetadata = source.extensions().keySet().stream()
                .anyMatch(key -> key.startsWith("gguf.metadata."));
        if (hasFlattenedLegacyMetadata) {
            diagnostics.add(new CompatibilityReport.Diagnostic(
                    CompatibilityReport.Severity.WARNING,
                    "GGUF_TYPED_METADATA_FLATTENED",
                    "Legacy AMIR descriptors contain rendered GGUF metadata strings without their original types."));
            partial = true;
        }

        boolean hasOpaqueExtensions = !source.extensions().isEmpty()
                || source.tensors().stream().anyMatch(tensor -> !tensor.extensions().isEmpty());
        if (hasOpaqueExtensions && !"gguf".equalsIgnoreCase(source.sourceFormat())) {
            diagnostics.add(new CompatibilityReport.Diagnostic(
                    CompatibilityReport.Severity.INFO,
                    "OPAQUE_METADATA_REQUIRES_MAPPING",
                    "This conversion path does not preserve all opaque source extensions."));
            partial = true;
        }

        if ("unknown".equalsIgnoreCase(source.architecture())) {
            diagnostics.add(new CompatibilityReport.Diagnostic(
                    CompatibilityReport.Severity.WARNING,
                    "ARCHITECTURE_UNSPECIFIED",
                    "Safetensors can store the tensor inventory, but architecture configuration is unavailable."));
            partial = true;
        }

        if (source.graphCollection().isPresent()
                || source.assetCollection().isPresent() || source.componentCollection().isPresent()) {
            diagnostics.add(new CompatibilityReport.Diagnostic(
                    CompatibilityReport.Severity.WARNING,
                    "AMIR_TYPED_LAYER_NOT_REPRESENTABLE",
                    "Safetensors preserves the typed architecture descriptor, but cannot encode computation "
                            + "graphs, assets, or components."));
            partial = true;
        }

        boolean unsupported = diagnostics.stream().anyMatch(d -> d.severity() == CompatibilityReport.Severity.ERROR);
=======
                                + "'. No verified Safetensors conversion decoder is available.",
                        path));
            }
        }

        return report(diagnostics);
    }


    @Override
    public List<TransformationStep> planTransformations(ModelDescriptor source) {
        List<TransformationStep> steps = new ArrayList<>();
        boolean fromGguf = "gguf".equalsIgnoreCase(source.sourceFormat());
        for (TensorDescriptor tensor : source.tensors()) {
            String tensorPath = "/tensors/" + pointerSegment(tensor.name());
            String type = tensor.dataType().toUpperCase(Locale.ROOT);
            if (fromGguf && SafetensorsTensorEncodingRegistry.isDequantized(type)) {
                steps.add(new TransformationStep(
                        tensorPath + "/dataType",
                        TransformationStep.Action.DEQUANTIZE,
                        type,
                        "F32",
                        "Safetensors stores scalar values; the GGML block representation is expanded to F32"));
            } else if (SafetensorsTensorEncodingRegistry.supports(type)) {
                steps.add(new TransformationStep(
                        tensorPath + "/payload",
                        TransformationStep.Action.PRESERVE,
                        type,
                        type,
                        "Tensor payload representation is copied without dtype conversion"));
            }
            if (fromGguf && tensor.shape().size() > 1) {
                List<Long> targetShape = new ArrayList<>(tensor.shape());
                java.util.Collections.reverse(targetShape);
                steps.add(new TransformationStep(
                        tensorPath + "/shape",
                        TransformationStep.Action.REWRITE,
                        tensor.shape().toString(),
                        targetShape.toString(),
                        "GGML dimension order is reversed for Safetensors shape order"));
            }
        }
        appendEnvelopeRewrites(source, steps);
        appendOmissions(source, steps);
        return List.copyOf(steps);
    }


    private static void appendEnvelopeRewrites(ModelDescriptor source, List<TransformationStep> steps) {
        source.metadata().keySet().forEach(key -> steps.add(rewrite(
                "/metadata/" + pointerSegment(key), "source metadata",
                "namespaced Safetensors metadata")));
        source.typedMetadata().keySet().forEach(key -> steps.add(rewrite(
                "/typedMetadata/" + pointerSegment(key), "typed AMIR metadata",
                "versioned Safetensors metadata envelope")));
        source.architectureDescriptor().ifPresent(descriptor -> steps.add(rewrite(
                "/architectureDescriptor", "typed architecture descriptor",
                "versioned Safetensors architecture envelope")));
        source.graphCollection().ifPresent(collection -> steps.add(rewrite(
                "/graphs", "AMIR graph collection", "versioned Safetensors graph envelope")));
        source.assetCollection().ifPresent(collection -> steps.add(rewrite(
                "/assets", "AMIR asset collection", "versioned Safetensors asset envelope")));
        source.componentCollection().ifPresent(collection -> steps.add(rewrite(
                "/components", "AMIR component collection", "versioned Safetensors component envelope")));
        source.tensors().forEach(tensor -> {
            tensor.tensorType().ifPresent(type -> steps.add(rewrite(
                    "/tensors/" + pointerSegment(tensor.name()) + "/type",
                    "typed AMIR tensor metadata", "versioned Safetensors tensor-type envelope")));
            if ("gguf".equalsIgnoreCase(source.sourceFormat())) {
                tensor.extensions().keySet().forEach(key -> steps.add(rewrite(
                        "/tensors/" + pointerSegment(tensor.name()) + "/extensions/" + pointerSegment(key),
                        "GGUF tensor extension", "Safetensors namespaced metadata envelope")));
            }
        });
        if ("gguf".equalsIgnoreCase(source.sourceFormat())) {
            source.extensions().keySet().forEach(key -> steps.add(rewrite(
                    "/extensions/" + pointerSegment(key),
                    "GGUF model extension", "Safetensors namespaced metadata envelope")));
        }
    }

    private static TransformationStep rewrite(String path, String source, String target) {
        return new TransformationStep(path, TransformationStep.Action.REWRITE,
                source, target, "The target adapter persists this AMIR value in its metadata envelope");
    }

    private static void appendOmissions(ModelDescriptor source, List<TransformationStep> steps) {
        boolean ggufEnvelope = "gguf".equalsIgnoreCase(source.sourceFormat());
        AmirFormatCapabilities profile = "gguf".equalsIgnoreCase(source.sourceFormat())
                ? AmirFormatCapabilities.safetensorsFromGguf() : AmirFormatCapabilities.safetensors();
        new AmirFidelityEvaluator().evaluate(source, profile)
                .diagnostics().stream()
                .filter(diagnostic -> diagnostic.code().startsWith("UNTRANSFERRED_"))
                .filter(diagnostic -> diagnostic.path().isPresent())
                .forEach(diagnostic -> steps.add(new TransformationStep(
                        diagnostic.path().orElseThrow(),
                        ggufEnvelope ? TransformationStep.Action.REWRITE : TransformationStep.Action.OMIT,
                        diagnostic.code().substring("UNTRANSFERRED_".length()),
                        ggufEnvelope ? "Safetensors namespaced metadata envelope" : "not represented",
                        ggufEnvelope
                                ? "Opaque source extension is retained as namespaced Safetensors metadata"
                                : diagnostic.message())));
    }


    private static String pointerSegment(String value) {
        return value.replace("~", "~0").replace("/", "~1");
    }

    private static CompatibilityReport report(List<CompatibilityReport.Diagnostic> diagnostics) {
        boolean unsupported = diagnostics.stream().anyMatch(
                diagnostic -> diagnostic.severity() == CompatibilityReport.Severity.ERROR);
        boolean partial = diagnostics.stream().anyMatch(
                diagnostic -> diagnostic.severity() == CompatibilityReport.Severity.WARNING);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        return new CompatibilityReport(
                unsupported ? CompatibilityReport.ConversionFidelity.UNSUPPORTED
                        : partial ? CompatibilityReport.ConversionFidelity.PARTIAL
                        : CompatibilityReport.ConversionFidelity.FULL,
                diagnostics);
    }
}
