package tech.kayys.aljabr.converter.ir;

import java.nio.ByteBuffer;

/** Focused SafetensorsTernaryQuantizationDecoder GGML block decoders used by the Safetensors adapter. */
final class SafetensorsTernaryQuantizationDecoder {
    private SafetensorsTernaryQuantizationDecoder() { }

static void decode(String type, byte[] source, int base, ByteBuffer values) {
        switch (type) {
            case "TQ1_0" -> dequantizeTQ1Block(source, base, values);
            case "TQ2_0" -> dequantizeTQ2Block(source, base, values);
            default -> throw new IllegalArgumentException("Unsupported ternary type: " + type);
        }
    }

    /** Decodes one 256-value TQ1_0 block using GGML's base-3 packed ternary digits. */
    private static void dequantizeTQ1Block(byte[] source, int base, ByteBuffer values) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base + 52] & 0xff, source[base + 53] & 0xff);
        int highBase = base + 48;
        int[] powersOfThree = {1, 3, 9, 27, 81};

        // GGML emits the first 32 low-plane bytes, then the final 16-byte group.
        for (int groupStart = 0; groupStart < 48; groupStart += (groupStart == 0 ? 32 : 16)) {
            int groupLength = groupStart == 0 ? 32 : 16;
            for (int plane = 0; plane < 5; plane++) {
                for (int lane = 0; lane < groupLength; lane++) {
                    int packed = source[base + groupStart + lane] & 0xff;
                    int digit = (packed * powersOfThree[plane]) & 0xff;
                    int ternary = (digit * 3) >>> 8;
                    values.putFloat((ternary - 1) * scale);
                }
            }
        }
        // Four high-plane bytes carry four additional ternary values per plane.
        for (int plane = 0; plane < 4; plane++) {
            for (int lane = 0; lane < 4; lane++) {
                int packed = source[highBase + lane] & 0xff;
                int digit = (packed * powersOfThree[plane]) & 0xff;
                int ternary = (digit * 3) >>> 8;
                values.putFloat((ternary - 1) * scale);
            }
        }
    }

    /** Decodes one 256-value TQ2_0 block in GGML's four bit-plane groups. */
    private static void dequantizeTQ2Block(byte[] source, int base, ByteBuffer values) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        int quantizedBase = base + 2;
        for (int byteGroup = 0; byteGroup < 64; byteGroup += 32) {
            for (int plane = 0; plane < 4; plane++) {
                int shift = plane * 2;
                for (int lane = 0; lane < 32; lane++) {
                    int quantized = ((source[quantizedBase + byteGroup + lane] & 0xff) >>> shift) & 0x03;
                    values.putFloat((quantized - 1) * scale);
                }
            }
        }
    }
}
