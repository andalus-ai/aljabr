package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.TargetFormatCapability;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;
import tech.kayys.aljabr.spi.model.ir.TransformationStep;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Metadata-only compatibility assessment for writing AMIR tensors as
 * Safetensors. Quantized GGML block encodings are not silently treated as
 * ordinary scalar dtypes.
 */
public final class SafetensorsTargetCapability implements TargetFormatCapability {

    private static final Set<String> SUPPORTED = Set.of(
            "BF16", "F16", "F32", "F64", "F8_E4M3", "F8_E5M2",
            "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL");

    private static final Set<String> GGML_QUANTIZED = Set.of(
            "Q1_0", "MXFP4", "NVFP4", "TQ1_0", "TQ2_0", "IQ1_M", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS",
            "IQ4_NL", "IQ4_XS", "Q2_0", "Q2_K", "Q3_K", "Q4_K",
            "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0");

    @Override
    public String targetFormat() {
        return "safetensors";
    }

    @Override
    public CompatibilityReport assess(ModelDescriptor source) {
        List<CompatibilityReport.Diagnostic> diagnostics = new ArrayList<>(
                new AmirFidelityEvaluator().evaluate(source, AmirFormatCapabilities.safetensors()).diagnostics());

        for (TensorDescriptor tensor : source.tensors()) {
            String type = tensor.dataType().toUpperCase(Locale.ROOT);
            String path = "/tensors/" + pointerSegment(tensor.name()) + "/dataType";
            if (GGML_QUANTIZED.contains(type)) {
            if (Set.of("Q1_0", "MXFP4", "NVFP4", "TQ1_0", "TQ2_0", "IQ1_M", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "IQ4_NL", "IQ4_XS", "Q2_0", "Q2_K", "Q3_K", "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0").contains(type)) {
                diagnostics.add(new CompatibilityReport.Diagnostic(
                        CompatibilityReport.Severity.WARNING,
                        "GGML_QUANTIZATION_DEQUANTIZED",
                        "Tensor '" + tensor.name() + "' will be dequantized to F32; quantized storage "
                                + "and exact quantized values are not preserved.",
                        path));
            } else if (!SUPPORTED.contains(type)) {
                diagnostics.add(new CompatibilityReport.Diagnostic(
                        CompatibilityReport.Severity.ERROR,
                        "SAFETENSORS_DTYPE_UNSUPPORTED",
                        "Tensor '" + tensor.name() + "' uses '" + tensor.dataType()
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
            if (fromGguf && DEQUANTIZABLE_GGML.contains(type)) {
                steps.add(new TransformationStep(
                        tensorPath + "/dataType",
                        TransformationStep.Action.DEQUANTIZE,
                        type,
                        "F32",
                        "Safetensors stores scalar values; the GGML block representation is expanded to F32"));
            } else if (SUPPORTED.contains(type)) {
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
        appendOmissions(source, steps);
        return List.copyOf(steps);
    }

    private static void appendOmissions(ModelDescriptor source, List<TransformationStep> steps) {
        boolean ggufEnvelope = "gguf".equalsIgnoreCase(source.sourceFormat());
        new AmirFidelityEvaluator().evaluate(source, AmirFormatCapabilities.safetensors())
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
        return new CompatibilityReport(
                unsupported ? CompatibilityReport.ConversionFidelity.UNSUPPORTED
                        : partial ? CompatibilityReport.ConversionFidelity.PARTIAL
                        : CompatibilityReport.ConversionFidelity.FULL,
                diagnostics);
    }
}
