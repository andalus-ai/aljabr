package tech.kayys.aljabr.converter.ir;

import java.util.Locale;
import java.util.Map;
import java.util.Optional;

/**
 * Single source of truth for tensor encodings accepted by the
 * GGUF-to-Safetensors writer and its compatibility preflight.
 *
 * <p>Each entry describes the source payload layout. Quantized entries are
 * expanded to F32; scalar entries are copied byte-for-byte.
 */
final class SafetensorsTensorEncodingRegistry {
    private SafetensorsTensorEncodingRegistry() { }

    record Layout(String sourceType, String targetType, int bytesPerBlock,
                  int elementsPerBlock, boolean dequantized) {
        Layout {
            if (sourceType == null || targetType == null || bytesPerBlock <= 0 || elementsPerBlock <= 0) {
                throw new IllegalArgumentException("Invalid Safetensors tensor encoding layout");
            }
        }
    }

    private static Layout raw(String type, int bytes) {
        return new Layout(type, type, bytes, 1, false);
    }

    private static Layout quantized(String type, int bytes, int elements) {
        return new Layout(type, "F32", bytes, elements, true);
    }

    private static final Map<String, Layout> LAYOUTS = Map.ofEntries(
            Map.entry("BF16", raw("BF16", 2)),
            Map.entry("F16", raw("F16", 2)),
            Map.entry("F32", raw("F32", 4)),
            Map.entry("F64", raw("F64", 8)),
            Map.entry("F8_E4M3", raw("F8_E4M3", 1)),
            Map.entry("F8_E5M2", raw("F8_E5M2", 1)),
            Map.entry("I8", raw("I8", 1)),
            Map.entry("I16", raw("I16", 2)),
            Map.entry("I32", raw("I32", 4)),
            Map.entry("I64", raw("I64", 8)),
            Map.entry("U8", raw("U8", 1)),
            Map.entry("U16", raw("U16", 2)),
            Map.entry("U32", raw("U32", 4)),
            Map.entry("U64", raw("U64", 8)),
            Map.entry("BOOL", raw("BOOL", 1)),
            Map.entry("Q1_0", quantized("Q1_0", 18, 128)),
            Map.entry("MXFP4", quantized("MXFP4", 17, 32)),
            Map.entry("NVFP4", quantized("NVFP4", 36, 64)),
            Map.entry("TQ1_0", quantized("TQ1_0", 54, 256)),
            Map.entry("TQ2_0", quantized("TQ2_0", 66, 256)),
            Map.entry("IQ1_M", quantized("IQ1_M", 56, 256)),
            Map.entry("IQ1_S", quantized("IQ1_S", 50, 256)),
            Map.entry("IQ2_XXS", quantized("IQ2_XXS", 66, 256)),
            Map.entry("IQ2_XS", quantized("IQ2_XS", 74, 256)),
            Map.entry("IQ2_S", quantized("IQ2_S", 82, 256)),
            Map.entry("IQ3_S", quantized("IQ3_S", 110, 256)),
            Map.entry("IQ3_XXS", quantized("IQ3_XXS", 98, 256)),
            Map.entry("IQ4_NL", quantized("IQ4_NL", 18, 32)),
            Map.entry("IQ4_XS", quantized("IQ4_XS", 136, 256)),
            Map.entry("Q2_0", quantized("Q2_0", 18, 64)),
            Map.entry("Q2_K", quantized("Q2_K", 84, 256)),
            Map.entry("Q3_K", quantized("Q3_K", 110, 256)),
            Map.entry("Q4_K", quantized("Q4_K", 144, 256)),
            Map.entry("Q5_K", quantized("Q5_K", 176, 256)),
            Map.entry("Q4_0", quantized("Q4_0", 18, 32)),
            Map.entry("Q4_1", quantized("Q4_1", 20, 32)),
            Map.entry("Q5_0", quantized("Q5_0", 22, 32)),
            Map.entry("Q5_1", quantized("Q5_1", 24, 32)),
            Map.entry("Q8_0", quantized("Q8_0", 34, 32)),
            Map.entry("Q6_K", quantized("Q6_K", 210, 256))
    );

    static Optional<Layout> find(String dtype) {
        if (dtype == null) return Optional.empty();
        return Optional.ofNullable(LAYOUTS.get(dtype.trim().toUpperCase(Locale.ROOT)));
    }

    static boolean supports(String dtype) {
        return find(dtype).isPresent();
    }

    static boolean isDequantized(String dtype) {
        return find(dtype).map(Layout::dequantized).orElse(false);
    }
}
