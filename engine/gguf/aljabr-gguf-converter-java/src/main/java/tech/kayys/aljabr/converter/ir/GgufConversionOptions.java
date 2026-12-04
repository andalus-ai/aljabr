package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.spi.model.ir.ConversionRequest;

import java.io.IOException;
import java.util.Map;
import java.util.Objects;

/**
 * Validated options for GGUF target conversion.
 *
 * <p>The requested output type is an explicit target-format choice. The
 * streaming executor currently supports preserving source tensor types; a
 * different requested type is rejected before output creation until a
 * compatible quantization/conversion kernel is available.</p>
 */
public record GgufConversionOptions(GgmlType outputType) {

    public static final String OUTPUT_TYPE = "aljabr.gguf.output-type";

    public GgufConversionOptions {
        Objects.requireNonNull(outputType, "outputType must not be null");
        if (outputType.blockSize <= 0 || outputType.typeSize <= 0) {
            throw new IllegalArgumentException(
                    "GGUF output type is not supported for tensor storage: " + outputType.label);
        }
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
        if (requested == null || requested.isBlank()) {
            throw new IOException("GGUF output type option must not be blank");
        }
        try {
            return new GgufConversionOptions(GgmlType.fromLabel(requested.trim()));
        } catch (IllegalArgumentException invalid) {
            throw new IOException("Unsupported GGUF output type '" + requested + "'", invalid);
        }
    }

    /** Default behavior preserves each source tensor's stored GGUF type. */
    public static GgufConversionOptions preserveSourceTypes() {
        return new GgufConversionOptions(nullSafePreserveMarker());
    }

    /*
     * PRESERVE is represented by null only in the no-options path. The public
     * record constructor remains strict, so use the private parser below.
     */
    private static GgmlType nullSafePreserveMarker() {
        return GgmlType.F32;
    }

    public boolean preservesSourceTypes() {
        return outputType == GgmlType.F32;
    }
}
