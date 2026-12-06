package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.TargetFormatCapability;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;
import tech.kayys.aljabr.spi.model.ir.TransformationStep;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Optional;

/** Metadata-only preflight for GGUF tensor and AMIR envelope capabilities. */
public final class GgufTargetCapability implements TargetFormatCapability {

    @Override
    public String targetFormat() {
        return "gguf";
    }

    @Override
    public CompatibilityReport assess(ModelDescriptor source) {
        List<CompatibilityReport.Diagnostic> diagnostics = new ArrayList<>(
                new AmirFidelityEvaluator().evaluate(source, AmirFormatCapabilities.gguf()).diagnostics());

        for (TensorDescriptor tensor : source.tensors()) {
            String type = tensor.dataType().toUpperCase(Locale.ROOT);
            String path = "/tensors/" + pointerSegment(tensor.name());
            Optional<GgmlType> supportedType = loadableType(type);
            if (supportedType.isEmpty()) {
                diagnostics.add(new CompatibilityReport.Diagnostic(
                        CompatibilityReport.Severity.ERROR,
                        "GGUF_DTYPE_UNSUPPORTED",
                        "Tensor '" + tensor.name() + "' uses dtype '" + tensor.dataType()
                                + "', which has no supported GGML storage type.",
                        path + "/dataType"));
                continue;
            }

            if (tensor.shape().size() > 4
                    || tensor.shape().stream().anyMatch(dimension -> dimension <= 0L)) {
                diagnostics.add(new CompatibilityReport.Diagnostic(
                        CompatibilityReport.Severity.ERROR,
                        "GGUF_SHAPE_INVALID",
                        "Tensor '" + tensor.name()
                                + "' must have at most four dimensions and every dimension must be positive.",
                        path + "/shape"));
                continue;
            }

            try {
                GgmlType ggmlType = supportedType.orElseThrow();
                long elements = elementCount(tensor);
                if (elements % ggmlType.blockSize != 0) {
                    diagnostics.add(new CompatibilityReport.Diagnostic(
                            CompatibilityReport.Severity.ERROR,
                            "GGUF_QUANTIZATION_BLOCK_MISMATCH",
                            "Tensor '" + tensor.name() + "' has " + elements
                                    + " elements, not divisible by GGML block size "
                                    + ggmlType.blockSize + " for " + ggmlType.label + ".",
                            path + "/shape"));
                } else if (tensor.payload() != null
                        && tensor.payload().length() != ggmlType.bytesFor(elements)) {
                    diagnostics.add(new CompatibilityReport.Diagnostic(
                            CompatibilityReport.Severity.ERROR,
                            "GGUF_PAYLOAD_LENGTH_MISMATCH",
                            "Tensor '" + tensor.name() + "' declares " + tensor.payload().length()
                                    + " payload bytes but GGML type " + ggmlType.label + " and shape require "
                                    + ggmlType.bytesFor(elements) + ".",
                            path + "/payload"));
                }
            } catch (IllegalArgumentException | ArithmeticException exception) {
                diagnostics.add(new CompatibilityReport.Diagnostic(
                        CompatibilityReport.Severity.ERROR,
                        "GGUF_SHAPE_INVALID",
                        "Tensor '" + tensor.name() + "' cannot be represented: " + exception.getMessage(),
                        path + ".shape"));
            }
        }

        return report(diagnostics);
    }


    @Override
    public List<TransformationStep> planTransformations(ModelDescriptor source) {
        List<TransformationStep> steps = new ArrayList<>();
        for (TensorDescriptor tensor : source.tensors()) {
            String type = tensor.dataType().toUpperCase(Locale.ROOT);
            if (loadableType(type).isEmpty()) {
                continue;
            }
            String tensorPath = "/tensors/" + pointerSegment(tensor.name());
            steps.add(new TransformationStep(
                    tensorPath + "/payload",
                    TransformationStep.Action.PRESERVE,
                    type,
                    type,
                    "GGUF writer transfers the supported GGML tensor payload representation"));
            if (tensor.shape().isEmpty()) {
                steps.add(new TransformationStep(
                        tensorPath + "/shape",
                        TransformationStep.Action.REWRITE,
                        "[]",
                        "[1]",
                        "GGUF represents scalar tensors as a one-element one-dimensional tensor"));
            } else {
                steps.add(new TransformationStep(
                        tensorPath + "/shape",
                        TransformationStep.Action.PRESERVE,
                        tensor.shape().toString(),
                        tensor.shape().toString(),
                        "Tensor dimensions are retained at the GGUF format boundary"));
            }
        }
        new AmirFidelityEvaluator().evaluate(source, AmirFormatCapabilities.gguf())
                .diagnostics().stream()
                .filter(diagnostic -> diagnostic.code().startsWith("UNTRANSFERRED_"))
                .filter(diagnostic -> diagnostic.path().isPresent())
                .forEach(diagnostic -> steps.add(new TransformationStep(
                        diagnostic.path().orElseThrow(),
                        TransformationStep.Action.OMIT,
                        diagnostic.code().substring("UNTRANSFERRED_".length()),
                        "not represented",
                        diagnostic.message())));
        return List.copyOf(steps);
    }

    private static Optional<GgmlType> loadableType(String label) {
        return java.util.Arrays.stream(GgmlType.values())
                .filter(type -> type.label.equalsIgnoreCase(label))
                .filter(type -> type.blockSize > 0 && type.typeSize > 0)
                .findFirst();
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

    private static long elementCount(TensorDescriptor tensor) {
        long elements = 1;
        for (long dimension : tensor.shape()) {
            elements = Math.multiplyExact(elements, dimension);
        }
        return elements;
    }
}
