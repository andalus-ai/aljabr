package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.spi.model.ir.ConversionRequest;

import java.io.IOException;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Validated options for GGUF target conversion.
 *
 * <p>An empty output type preserves each source tensor's stored type. An
 * explicit type is a requested target representation; the streaming executor
 * currently accepts it only when every source tensor already has that type.
 * Requantization is deliberately rejected until a compatible conversion
 * kernel is available.</p>
 */
public record GgufConversionOptions(Optional<GgmlType> outputType) {

    public static final String OUTPUT_TYPE = "aljabr.gguf.output-type";

    public GgufConversionOptions {
        outputType = Objects.requireNonNull(outputType, "outputType must not be null");
        outputType.ifPresent(type -> {
            if (type.blockSize <= 0 || type.typeSize <= 0) {
                throw new IllegalArgumentException(
                        "GGUF output type is not supported for tensor storage: " + type.label);
            }
        });
    }

    /** Parse and validate GGUF-specific options from the format-neutral request. */
    public static GgufConversionOptions from(ConversionRequest request) throws IOException {
        Objects.requireNonNull(request, "request must not be null");
        Map<String, String> options = request.options();
        for (String key : options.keySet()) {
            if (!OUTPUT_TYPE.equals(key)) {
                throw new IOException("Unsupported GGUF conversion option: " + key);
            }
        }

        String requested = options.get(OUTPUT_TYPE);
        if (requested == null) {
            return preserveSourceTypes();
        }
        if (requested.isBlank()) {
            throw new IOException("GGUF output type option must not be blank");
        }
        try {
            return new GgufConversionOptions(Optional.of(GgmlType.fromLabel(requested.trim())));
        } catch (IllegalArgumentException invalid) {
            throw new IOException("Unsupported GGUF output type '" + requested + "'", invalid);
        }
    }

    public static GgufConversionOptions preserveSourceTypes() {
        return new GgufConversionOptions(Optional.empty());
    }
}
