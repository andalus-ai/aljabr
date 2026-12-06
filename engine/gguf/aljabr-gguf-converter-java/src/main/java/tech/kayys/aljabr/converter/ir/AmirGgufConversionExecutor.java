package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.gguf.core.GgufMetaValue;
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ConversionExecutionResult;
import tech.kayys.aljabr.spi.model.ir.ConversionPlan;
import tech.kayys.aljabr.spi.model.ir.ConversionRequest;
import tech.kayys.aljabr.spi.model.ir.ModelConversionExecutor;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.MetadataValue;
import tech.kayys.aljabr.spi.model.ir.PayloadReference;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.io.IOException;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Executes AMIR conversions to GGUF without materializing tensor payloads.
 *
<<<<<<< HEAD
 * <p>Source metadata and opaque model/tensor extensions are carried as
 * namespaced GGUF string metadata. Typed graph, asset, and component layers
 * have no GGUF representation in this writer and therefore require an
 * explicitly acknowledged PARTIAL conversion plan.
=======
 * <p>Source metadata, opaque model/tensor extensions, and versioned AMIR
 * graph, asset, and component envelopes are carried as GGUF metadata. Fidelity
 * requirements are evaluated from the shared target-format capability profile.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
 */
public final class AmirGgufConversionExecutor implements ModelConversionExecutor {

    private static final String TARGET_FORMAT = "gguf";

    @Override
    public boolean supports(String sourceFormat, String targetFormat) {
        return sourceFormat != null && !sourceFormat.isBlank()
                && TARGET_FORMAT.equalsIgnoreCase(targetFormat);
    }

    @Override
    public ConversionExecutionResult execute(
            ModelDescriptor model, ConversionPlan plan, ConversionRequest request) throws IOException {
        Objects.requireNonNull(model, "model must not be null");
        Objects.requireNonNull(plan, "plan must not be null");
        Objects.requireNonNull(request, "request must not be null");
        validatePlan(model, plan, request);

        if (!"file".equalsIgnoreCase(request.output().getScheme())) {
            throw new IOException("GGUF executor requires a file: output URI: " + request.output());
        }
        GgufConversionOptions options = GgufConversionOptions.from(request);

        Path target = Path.of(request.output()).toAbsolutePath().normalize();
        List<StreamingGgufWriter.TensorPayload> tensors = new ArrayList<>(model.tensors().size());
        List<TensorDescriptor> tensorsWithPreservedTypeMetadata = new ArrayList<>();
        List<TensorDescriptor> tensorsWithTransformedTypeMetadata = new ArrayList<>();
        long payloadBytes = 0L;
        for (TensorDescriptor tensor : model.tensors()) {
            PayloadReference payload = tensor.payload();
            if (payload == null) {
                throw new IOException("Tensor '" + tensor.name() + "' has no payload reference");
            }
            Path source = filePath(payload.source());
            if (target.equals(source)) {
                throw new IOException("Output must not replace a source tensor container: " + source);
            }
            GgmlType sourceType;
            try {
                sourceType = GgmlType.fromLabel(tensor.dataType());
            } catch (IllegalArgumentException unsupported) {
                throw new IOException("Tensor '" + tensor.name() + "' uses unsupported GGUF dtype '"
                        + tensor.dataType() + "'", unsupported);
            }
            long[] shape = ggufShape(tensor, model.sourceFormat());
            long offset = absoluteOffset(payload, source, model.sourceFormat());
            validatePayload(tensor, payload, source, offset, sourceType);

            GgmlType targetType = options.outputType().orElse(sourceType);
            GgufTensorPayloadTransformer transformer = GgufTensorPayloadTransformerRegistry.resolve(
                    tensor, shape, sourceType, targetType);
            long elements = elementCount(shape, tensor.name());
            long outputLength = transformer == null
                    ? payload.length()
                    : transformer.outputLength(payload.length(), elements);
            long expectedOutputLength;
            try {
                expectedOutputLength = targetType.bytesFor(elements);
            } catch (IllegalArgumentException invalidLayout) {
                throw new IOException("Tensor '" + tensor.name() + "' cannot be represented as "
                        + targetType.label, invalidLayout);
            }
            if (outputLength != expectedOutputLength) {
                throw new IOException("Tensor '" + tensor.name() + "' encoder produced an invalid "
                        + targetType.label + " payload size");
            }
            try {
                payloadBytes = Math.addExact(payloadBytes, outputLength);
            } catch (ArithmeticException overflow) {
                throw new IOException("Total tensor payload size overflows long", overflow);
            }
            tensors.add(new StreamingGgufWriter.TensorPayload(
<<<<<<< HEAD
                    tensor.name(),
<<<<<<< HEAD
                    tensor.shape().stream().mapToLong(Long::longValue).toArray(),
=======
                    ggufShape(tensor),
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
                    type,
                    source,
                    offset,
                    payload.length()));
=======
                    tensor.name(), shape, targetType, source, offset,
                    payload.length(), outputLength, transformer));
            if (transformer == null) {
                tensorsWithPreservedTypeMetadata.add(tensor);
            } else {
                tensorsWithTransformedTypeMetadata.add(tensor);
            }
>>>>>>> 38d5e6f0c461a09acd2df1133ca9f91924be173b
        }

        Map<String, GgufMetaValue> metadata = metadata(
                model, tensorsWithPreservedTypeMetadata, tensorsWithTransformedTypeMetadata);
        StreamingGgufWriter.WriteResult written = StreamingGgufWriter.write(
                target, metadata, tensors, ggufAlignment(model));
        return new ConversionExecutionResult(
                model.sourceFormat(),
                TARGET_FORMAT,
                written.output().toUri(),
                tensors.size(),
                payloadBytes,
                plan.compatibility(),
                untransferredKeys(model));
    }

    private static long elementCount(long[] shape, String tensorName) throws IOException {
        try {
            long elements = 1L;
            for (long dimension : shape) elements = Math.multiplyExact(elements, dimension);
            return elements;
        } catch (ArithmeticException overflow) {
            throw new IOException("Tensor element count overflows for '" + tensorName + "'", overflow);
        }
    }

    private static void validatePlan(ModelDescriptor model, ConversionPlan plan, ConversionRequest request)
            throws IOException {
        if (!plan.sourceIdentity().equals(model.identity())) {
            throw new IOException("Conversion plan belongs to a different model identity");
        }
        if (!plan.sourceFormat().equalsIgnoreCase(model.sourceFormat())) {
            throw new IOException("Conversion plan source format does not match the AMIR descriptor");
        }
        if (!TARGET_FORMAT.equalsIgnoreCase(plan.targetFormat())) {
            throw new IOException("This executor only writes GGUF, not '" + plan.targetFormat() + "'");
        }
        CompatibilityReport.ConversionFidelity fidelity = plan.compatibility().fidelity();
        if (fidelity == CompatibilityReport.ConversionFidelity.UNSUPPORTED) {
            throw new IOException("Conversion plan is UNSUPPORTED: " + plan.compatibility().diagnostics());
        }
<<<<<<< HEAD
        boolean hasUnrepresentableLayers = "unknown".equalsIgnoreCase(model.architecture())
                || model.graphCollection().isPresent()
                || model.assetCollection().isPresent()
                || model.componentCollection().isPresent();
        if (hasUnrepresentableLayers && fidelity != CompatibilityReport.ConversionFidelity.PARTIAL) {
            throw new IOException("Typed architecture, graph, asset, or component layers require a PARTIAL plan");
=======
        GgufTargetCapability capability = new GgufTargetCapability();
        if (!plan.transformations().isEmpty()
                && !plan.transformations().equals(capability.planTransformations(model))) {
            throw new IOException("Conversion plan transformations do not match the target capability strategy");
        }
        CompatibilityReport assessed = capability.assess(model);
        if (assessed.fidelity() == CompatibilityReport.ConversionFidelity.UNSUPPORTED) {
            throw new IOException("GGUF target capability assessment is UNSUPPORTED: "
                    + assessed.diagnostics());
        }
        if (assessed.fidelity() == CompatibilityReport.ConversionFidelity.PARTIAL
                && fidelity == CompatibilityReport.ConversionFidelity.FULL) {
            throw new IOException("The target capability profile requires PARTIAL fidelity: "
                    + assessed.diagnostics());
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        }
        if (fidelity == CompatibilityReport.ConversionFidelity.PARTIAL && !request.acknowledgePartial()) {
            throw new IOException("GGUF conversion is PARTIAL; explicit acknowledgement is required: "
                    + plan.compatibility().diagnostics());
        }
    }

    private static int ggufAlignment(ModelDescriptor model) throws IOException {
        MetadataValue value = model.typedMetadata().get("general.alignment");
        if (value == null) return 32;
        if (!(value instanceof MetadataValue.Scalar scalar)
                || scalar.kind() != MetadataValue.Kind.UINT32) {
            throw new IOException("GGUF general.alignment must be a UINT32 scalar");
        }
        long alignment = (Long) scalar.value();
        if (alignment > Integer.MAX_VALUE) {
            throw new IOException("GGUF general.alignment exceeds the supported integer range: " + alignment);
        }
        return (int) alignment;
    }

    private static Map<String, GgufMetaValue> metadata(
            ModelDescriptor model,
            List<TensorDescriptor> tensorsWithPreservedTypeMetadata,
            List<TensorDescriptor> tensorsWithTransformedTypeMetadata) {
        Map<String, GgufMetaValue> result = new LinkedHashMap<>();
        result.put("general.architecture", GgufMetaValue.ofString(model.architecture()));
        result.put("general.name", GgufMetaValue.ofString(model.identity().id()));
        model.typedMetadata().forEach((key, value) -> {
            if (!key.equals("general.architecture") && !key.equals("general.alignment")) {
                result.put(key, toGgufMetadata(value));
            }
        });
        model.metadata().forEach((key, value) ->
                putUnique(result, "aljabr.source.metadata." + key, GgufMetaValue.ofString(value)));
        model.extensions().forEach((key, value) ->
                putUnique(result, "aljabr.source.extension." + key, GgufMetaValue.ofString(value)));
        // A transformed tensor's source TensorType must not override the target dtype
        // parsed from the GGUF tensor header. Preserve the rich envelope only for
        // tensors whose storage representation was not changed.
        AmirTensorTypeCodec.encode(tensorsWithPreservedTypeMetadata).forEach((key, value) ->
                putUnique(result, key, GgufMetaValue.ofString(value)));
        AmirTensorTypeCodec.encodeSourceTypes(tensorsWithTransformedTypeMetadata).forEach((key, value) ->
                putUnique(result, key, GgufMetaValue.ofString(value)));
        for (TensorDescriptor tensor : model.tensors()) {
            tensor.extensions().forEach((key, value) ->
                    putUnique(result, "aljabr.source.tensor."
                                    + metadataKeyPart(tensor.name()) + "." + metadataKeyPart(key),
                            GgufMetaValue.ofString(value)));
        }
        model.architectureDescriptor().ifPresent(descriptor ->
                putUnique(result, AmirArchitectureDescriptorCodec.KEY,
                        GgufMetaValue.ofString(AmirArchitectureDescriptorCodec.encode(descriptor))));
<<<<<<< HEAD
=======
        AmirModelLayerCodec.encode(model).forEach((key, value) ->
                putUnique(result, key, GgufMetaValue.ofString(value)));
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        return result;
    }


    private static GgufMetaValue toGgufMetadata(MetadataValue value) {
        if (value instanceof MetadataValue.Array array) {
            return new GgufMetaValue.ArrayVal(
                    tech.kayys.aljabr.gguf.core.GgufMetaType.valueOf(array.elementKind().name()),
                    array.values().stream().map(AmirGgufConversionExecutor::toGgufScalar).toList());
        }
        return toGgufScalar((MetadataValue.Scalar) value);
    }

    private static GgufMetaValue toGgufScalar(MetadataValue.Scalar value) {
        return switch (value.kind()) {
            case UINT8 -> new GgufMetaValue.UInt8Val((short) ((Long) value.value()).longValue());
            case INT8 -> new GgufMetaValue.Int8Val((byte) ((Integer) value.value()).intValue());
            case UINT16 -> new GgufMetaValue.UInt16Val((int) ((Long) value.value()).longValue());
            case INT16 -> new GgufMetaValue.Int16Val((short) ((Integer) value.value()).intValue());
            case UINT32 -> new GgufMetaValue.UInt32Val((Long) value.value());
            case INT32 -> new GgufMetaValue.Int32Val((Integer) value.value());
            case FLOAT32 -> new GgufMetaValue.Float32Val((Float) value.value());
            case BOOL -> new GgufMetaValue.BoolVal((Boolean) value.value());
            case STRING -> new GgufMetaValue.StringVal((String) value.value());
            case UINT64 -> new GgufMetaValue.UInt64Val((Long) value.value());
            case INT64 -> new GgufMetaValue.Int64Val((Long) value.value());
            case FLOAT64 -> new GgufMetaValue.Float64Val((Double) value.value());
        };
    }

    private static void putUnique(Map<String, GgufMetaValue> target, String key, GgufMetaValue value) {
        if (target.putIfAbsent(key, value) != null) {
            throw new IllegalArgumentException("GGUF metadata key collision while preserving AMIR source data: " + key);
        }
    }

    private static String metadataKeyPart(String value) {
        return Base64.getUrlEncoder().withoutPadding()
                .encodeToString(value.getBytes(StandardCharsets.UTF_8));
    }

    private static List<String> untransferredKeys(ModelDescriptor model) {
        List<String> keys = new ArrayList<>();
<<<<<<< HEAD
        model.graphCollection().ifPresent(ignored -> keys.add("model:graphCollection"));
        model.assetCollection().ifPresent(ignored -> keys.add("model:assetCollection"));
        model.componentCollection().ifPresent(ignored -> keys.add("model:componentCollection"));
=======
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        return List.copyOf(keys);
    }

    private static Path filePath(URI source) throws IOException {
        if (!"file".equalsIgnoreCase(source.getScheme())) {
            throw new IOException("Only file: payload references are supported: " + source);
        }
        try {
            return Path.of(source).toAbsolutePath().normalize();
        } catch (IllegalArgumentException invalid) {
            throw new IOException("Invalid payload file URI: " + source, invalid);
        }
    }

    private static long absoluteOffset(PayloadReference payload, Path source, String sourceFormat) throws IOException {
        if (payload.offsetBasis() == PayloadReference.OffsetBasis.CONTAINER) {
            return payload.offset();
        }
        if (!"safetensors".equalsIgnoreCase(sourceFormat)) {
            throw new IOException("DATA_SECTION offsets are currently supported only for Safetensors sources: "
                    + sourceFormat);
        }
        try (FileChannel channel = FileChannel.open(source, StandardOpenOption.READ)) {
            if (channel.size() < Long.BYTES) {
                throw new IOException("Safetensors container is shorter than its header prefix: " + source);
            }
            ByteBuffer prefix = ByteBuffer.allocate(Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            readFully(channel, prefix, 0L);
            prefix.flip();
            long headerLength = prefix.getLong();
            if (headerLength < 0L) {
                throw new IOException("Negative Safetensors header length: " + source);
            }
            try {
                long dataStart = Math.addExact(Long.BYTES, headerLength);
                if (dataStart > channel.size()) {
                    throw new IOException("Safetensors header extends beyond source file: " + source);
                }
                return Math.addExact(dataStart, payload.offset());
            } catch (ArithmeticException overflow) {
                throw new IOException("Safetensors payload offset overflows: " + source, overflow);
            }
        }
    }

<<<<<<< HEAD
=======
    /**
     * GGUF represents scalar tensors as a one-element, one-dimensional tensor.
     * AMIR keeps the source scalar shape empty; normalize only at this format boundary.
     */
    private static long[] ggufShape(TensorDescriptor tensor, String sourceFormat) {
        if (tensor.shape().isEmpty()) {
            return new long[] {1L};
        }
        long[] dimensions = tensor.shape().stream().mapToLong(Long::longValue).toArray();
        // Safetensors uses conventional outermost-first dimensions; GGUF stores
        // dimensions fastest-first. Reverse only at this format boundary so the
        // GGUF-to-Safetensors adapter can restore the original logical shape.
        if ("safetensors".equalsIgnoreCase(sourceFormat)) {
            for (int left = 0, right = dimensions.length - 1; left < right; left++, right--) {
                long value = dimensions[left];
                dimensions[left] = dimensions[right];
                dimensions[right] = value;
            }
        }
        return dimensions;
    }

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    private static void validatePayload(
            TensorDescriptor tensor, PayloadReference payload, Path source, long absoluteOffset, GgmlType type)
            throws IOException {
        long elements = 1L;
        try {
            for (long dimension : tensor.shape()) {
                elements = Math.multiplyExact(elements, dimension);
            }
<<<<<<< HEAD
            if (tensor.shape().isEmpty() || tensor.shape().size() > 4
=======
            if (tensor.shape().size() > 4
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
                    || tensor.shape().stream().anyMatch(dimension -> dimension <= 0L)) {
                throw new IOException("GGUF tensors require one to four positive dimensions: " + tensor.name());
            }
            if (type.blockSize <= 0 || type.typeSize <= 0 || elements % type.blockSize != 0L) {
                throw new IOException("Tensor '" + tensor.name() + "' cannot be represented by GGML type " + type.label);
            }
            long expectedBytes = Math.multiplyExact(elements / type.blockSize, type.typeSize);
            if (expectedBytes != payload.length()) {
                throw new IOException("Tensor '" + tensor.name() + "' declares " + payload.length()
                        + " bytes but GGUF dtype " + type.label + " and shape require " + expectedBytes);
            }
            long end = Math.addExact(absoluteOffset, payload.length());
            if (!Files.isRegularFile(source) || end > Files.size(source)) {
                throw new IOException("Tensor '" + tensor.name() + "' payload range exceeds source file: " + source);
            }
        } catch (ArithmeticException | IllegalArgumentException invalid) {
            throw new IOException("Invalid GGUF payload layout for tensor '" + tensor.name() + "'", invalid);
        }
    }

    private static void readFully(FileChannel channel, ByteBuffer buffer, long position) throws IOException {
        while (buffer.hasRemaining()) {
            int read = channel.read(buffer, position);
            if (read < 0) {
                throw new IOException("Unexpected end of file while reading Safetensors header");
            }
            if (read == 0) {
                Thread.onSpinWait();
                continue;
            }
            position += read;
        }
    }
}
