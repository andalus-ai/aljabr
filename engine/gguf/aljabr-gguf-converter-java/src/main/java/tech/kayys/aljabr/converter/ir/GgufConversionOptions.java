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
 * explicit type is a requested target representation. The Java streaming
 * executor supports F32 to F16, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K,
 * Q6_K, and Q8_0, plus source-type preservation; unsupported conversions
 * fail before the output is committed.</p>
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
