package tech.kayys.aljabr.converter.ir;

import java.nio.ByteBuffer;

/** Focused SafetensorsScalarQuantizationDecoder GGML block decoders used by the Safetensors adapter. */
final class SafetensorsScalarQuantizationDecoder {
    private SafetensorsScalarQuantizationDecoder() { }

static void decode(String type, byte[] source, int base, ByteBuffer values) throws java.io.IOException {
        if (type.equals("Q1_0")) { dequantizeQ1Block(source, base, values); return; }
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        if (type.equals("Q2_0")) {
            for (int j = 0; j < 64; j++) {
                int packedByte = source[base + 2 + (j >>> 2)] & 0xff;
                int quantized = (packedByte >>> ((j & 3) * 2)) & 0x03;
                values.putFloat((quantized - 1) * scale);
            }
            return;
        }
        if (type.equals("Q8_0")) {
            for (int j = 0; j < 32; j++) values.putFloat(source[base + 2 + j] * scale);
            return;
        }
        float minimum = switch (type) {
            case "Q4_1", "Q5_1" -> SafetensorsQuantizationSupport.halfToFloat(
                    source[base + 2] & 0xff, source[base + 3] & 0xff);
            default -> 0.0f;
        };
        int highBitsOffset = type.equals("Q5_0") ? base + 2 : base + 4;
        int quantizedValuesOffset = switch (type) {
            case "Q4_0" -> base + 2;
            case "Q4_1" -> base + 4;
            case "Q5_0" -> base + 6;
            case "Q5_1" -> base + 8;
            default -> throw new java.io.IOException("Unsupported scalar quantization type: " + type);
        };
        long highBits = type.startsWith("Q5")
                ? SafetensorsQuantizationSupport.readUInt32LE(source, highBitsOffset) : 0L;
        for (int j = 0; j < 16; j++) {
            int packedValue = source[quantizedValuesOffset + j] & 0xff;
            int quantized = packedValue & 0x0f;
            if (type.startsWith("Q5")) quantized |= (int) ((highBits >>> j) & 1L) << 4;
            values.putFloat(dequantizeValue(type, quantized, scale, minimum));
        }
        for (int j = 0; j < 16; j++) {
            int packedValue = source[quantizedValuesOffset + j] & 0xff;
            int quantized = packedValue >>> 4;
            if (type.startsWith("Q5")) quantized |= (int) ((highBits >>> (j + 16)) & 1L) << 4;
            values.putFloat(dequantizeValue(type, quantized, scale, minimum));
        }
    }

    /**
     * Decodes one 128-value GGML Q1_0 block. Each bit is one signed unit
     * multiplied by the FP16 scale: zero bits map to -d and one bits to +d.
     * Bits are consumed least-significant first, matching GGML reference order.
     */
    private static void dequantizeQ1Block(byte[] source, int base, ByteBuffer output) {
        float scale = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        for (int value = 0; value < 128; value++) {
            int packed = source[base + 2 + (value >>> 3)] & 0xff;
            int bit = (packed >>> (value & 7)) & 1;
            output.putFloat(bit == 1 ? scale : -scale);
        }
    }

    private static float dequantizeValue(String type, int quantized, float scale, float minimum) {
        return switch (type) {
            case "Q4_0" -> (quantized - 8) * scale;
            case "Q4_1", "Q5_1" -> quantized * scale + minimum;
            case "Q5_0" -> (quantized - 16) * scale;
            default -> throw new IllegalArgumentException("Unsupported quantization type: " + type);
        };
    }
}
