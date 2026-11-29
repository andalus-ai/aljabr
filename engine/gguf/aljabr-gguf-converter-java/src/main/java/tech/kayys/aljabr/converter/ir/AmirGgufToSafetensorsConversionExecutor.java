package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.safetensor.utils.StreamingSafetensorWriter;
import tech.kayys.aljabr.safetensor.utils.StreamingSafetensorWriter.TensorSpec;
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ConversionExecutionResult;
import tech.kayys.aljabr.spi.model.ir.ConversionPlan;
import tech.kayys.aljabr.spi.model.ir.ConversionRequest;
import tech.kayys.aljabr.spi.model.ir.ModelConversionExecutor;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.PayloadReference;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.io.IOException;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.channels.WritableByteChannel;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * Converts GGUF tensor payloads into Safetensors using bounded-memory streaming.
 *
 * <p>F8_E4M3/F8_E5M2, F32/F16/BF16/F64 and integer scalar payloads are copied without changing
 * their representation. Q1_0, MXFP4, NVFP4, TQ1_0, TQ2_0, IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, Q6_K, and Q8_0 are dequantized to F32. Other quantized
 * GGML encodings are rejected until a verified decoder is available.
 *
 * <p>GGUF scalar and array metadata is retained in a versioned, type-tagged
 * Safetensors metadata envelope. Opaque AMIR extensions are retained as
 * namespaced strings. Versioned envelopes preserve typed assets and
 * components without graph bindings; graph collections and graph-bound
 * components remain explicitly reported.
 */
public final class AmirGgufToSafetensorsConversionExecutor implements ModelConversionExecutor {

    private static final String SOURCE_FORMAT = "gguf";
    private static final String TARGET_FORMAT = "safetensors";

    @Override
    public boolean supports(String sourceFormat, String targetFormat) {
        return SOURCE_FORMAT.equalsIgnoreCase(sourceFormat)
                && TARGET_FORMAT.equalsIgnoreCase(targetFormat);
    }

    @Override
    public ConversionExecutionResult execute(
            ModelDescriptor model, ConversionPlan plan, ConversionRequest request) throws IOException {
        Objects.requireNonNull(model, "model must not be null");
        Objects.requireNonNull(plan, "plan must not be null");
        Objects.requireNonNull(request, "request must not be null");
        SafetensorsTransformationDispatcher.AppliedPlan transformations = validatePlan(model, plan, request);

        if (!"file".equalsIgnoreCase(request.output().getScheme())) {
            throw new IOException("Safetensors executor requires a file: output URI: " + request.output());
        }
        if (!request.options().isEmpty()) {
            throw new IOException("Unsupported Safetensors conversion options: " + request.options().keySet());
        }

        Path target = Path.of(request.output()).toAbsolutePath().normalize();
        List<TensorSpec> specs = new ArrayList<>(model.tensors().size());
        long outputBytes = 0L;
        for (TensorDescriptor tensor : model.tensors()) {
            PayloadReference payload = tensor.payload();
            if (payload == null) {
                throw new IOException("Tensor '" + tensor.name() + "' has no GGUF payload reference");
            }
            if (payload.offsetBasis() != PayloadReference.OffsetBasis.CONTAINER) {
                throw new IOException("GGUF payload references must use CONTAINER offsets: " + tensor.name());
            }
            Path source = filePath(payload.source());
            if (target.equals(source)) {
                throw new IOException("Output must not replace a source GGUF container: " + source);
            }
            String tensorPath = "/tensors/" + pointerSegment(tensor.name());
            if (SafetensorsTensorPayloadWriter.isDequantizedType(tensor.dataType())) {
                transformations.require(tensorPath + "/dataType", tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.DEQUANTIZE);
            } else {
                transformations.require(tensorPath + "/payload", tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.PRESERVE);
            }
            if (tensor.shape().size() > 1) {
                transformations.require(tensorPath + "/shape", tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE);
            }
            SafetensorsTensorPayloadWriter.TensorEncoding encoding = SafetensorsTensorPayloadWriter.encoding(tensor);
            SafetensorsTensorPayloadWriter.validatePayload(tensor, payload, source, encoding);
            try {
                outputBytes = Math.addExact(outputBytes, encoding.outputBytes(tensor));
            } catch (ArithmeticException overflow) {
                throw new IOException("Total Safetensors payload size overflows long", overflow);
            }
            specs.add(new TensorSpec(
                    tensor.name(),
                    encoding.safetensorsDtype(),
                    safetensorsShape(tensor, transformations),
                    encoding.outputBytes(tensor),
                    channel -> SafetensorsTensorPayloadWriter.writePayload(payload, source, tensor, encoding, channel)));
        }

        Map<String, String> metadata = SafetensorsMetadataEncoder.encode(model, transformations);
        Path parent = target.getParent();
        Files.createDirectories(parent);
        Path temporary = Files.createTempFile(parent, "aljabr-gguf-conversion-", ".partial");
        boolean committed = false;
        try {
            StreamingSafetensorWriter.write(temporary, specs, metadata);
            try {
                Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException unsupported) {
                Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING);
            }
            committed = true;
        } finally {
            if (!committed) {
                Files.deleteIfExists(temporary);
            }
        }

        return new ConversionExecutionResult(
                SOURCE_FORMAT, TARGET_FORMAT, target.toUri(), specs.size(), outputBytes,
                plan.compatibility(), untransferredKeys(model));
    }

    private static SafetensorsTransformationDispatcher.AppliedPlan validatePlan(
            ModelDescriptor model, ConversionPlan plan, ConversionRequest request) throws IOException {
        if (!SOURCE_FORMAT.equalsIgnoreCase(model.sourceFormat())
                || !SOURCE_FORMAT.equalsIgnoreCase(plan.sourceFormat())
                || !TARGET_FORMAT.equalsIgnoreCase(plan.targetFormat())
                || !plan.sourceIdentity().equals(model.identity())) {
            throw new IOException("Conversion plan does not match this GGUF model and Safetensors target");
        }
        SafetensorsTargetCapability capability = new SafetensorsTargetCapability();
        if (!plan.transformations().isEmpty()
                && !plan.transformations().equals(capability.planTransformations(model))) {
            throw new IOException("Conversion plan transformations do not match the target capability strategy");
        }
        CompatibilityReport assessed = capability.assess(model);
        CompatibilityReport.ConversionFidelity fidelity = plan.compatibility().fidelity();
        if (assessed.fidelity() == CompatibilityReport.ConversionFidelity.UNSUPPORTED
                || fidelity == CompatibilityReport.ConversionFidelity.UNSUPPORTED) {
            throw new IOException("Conversion plan is UNSUPPORTED: " + assessed.diagnostics());
        }
        if (assessed.fidelity() == CompatibilityReport.ConversionFidelity.PARTIAL
                && fidelity == CompatibilityReport.ConversionFidelity.FULL) {
            throw new IOException("The target capability profile requires PARTIAL fidelity: "
                    + assessed.diagnostics());
        }
        if (fidelity == CompatibilityReport.ConversionFidelity.PARTIAL && !request.acknowledgePartial()) {
            throw new IOException("GGUF-to-Safetensors conversion is PARTIAL; explicit acknowledgement is required");
        }
        return SafetensorsTransformationDispatcher.dispatch(plan);
    }

    private static List<Long> safetensorsShape(
            TensorDescriptor tensor, SafetensorsTransformationDispatcher.AppliedPlan transformations)
            throws IOException {
        if (tensor.shape().size() < 2
                || !transformations.has("/tensors/" + pointerSegment(tensor.name()) + "/shape",
                        tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE)) {
            return tensor.shape();
        }
        List<Long> reversed = new ArrayList<>(tensor.shape());
        java.util.Collections.reverse(reversed);
        return List.copyOf(reversed);
    }

    private static String pointerSegment(String value) {
        return value.replace("~", "~0").replace("/", "~1");
    }

    private static List<String> untransferredKeys(ModelDescriptor model) {
        return model.extensions().keySet().stream()
                .filter(key -> key.startsWith("gguf.metadata."))
                .sorted()
                .map(key -> "model:legacy-typed-metadata:" + key.substring("gguf.metadata.".length()))
                .toList();
    }

    private static Path filePath(URI source) throws IOException {
        if (!"file".equalsIgnoreCase(source.getScheme())) {
            throw new IOException("Only file: GGUF payload references are supported: " + source);
        }
        try {
            return Path.of(source).toAbsolutePath().normalize();
        } catch (IllegalArgumentException invalid) {
            throw new IOException("Invalid GGUF payload URI: " + source, invalid);
        }
    }

}
