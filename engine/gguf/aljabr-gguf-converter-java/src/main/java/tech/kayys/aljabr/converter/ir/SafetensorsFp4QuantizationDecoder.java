package tech.kayys.aljabr.converter.ir;

import java.nio.ByteBuffer;

/** Focused SafetensorsFp4QuantizationDecoder GGML block decoders used by the Safetensors adapter. */
final class SafetensorsFp4QuantizationDecoder {
    private SafetensorsFp4QuantizationDecoder() { }

static void decode(String type, byte[] source, int base, ByteBuffer values) {
        switch (type) {
            case "MXFP4" -> dequantizeMXFP4Block(source, base, values);
            case "NVFP4" -> dequantizeNVFP4Block(source, base, values);
            default -> throw new IllegalArgumentException("Unsupported FP4 type: " + type);
        }
    }

    /**
     * Decodes one 32-value MXFP4 block. GGML stores an E8M0 scale followed by
     * 16 bytes containing low-nibble values 0..15 and high-nibble values 16..31.
     * The shared E2M1 codebook is stored doubled, so the scale is E8M0 / 2.
     */
    private static void dequantizeMXFP4Block(byte[] source, int base, ByteBuffer output) {
        float scale = e8m0ToFloatHalf(source[base] & 0xff);
        for (int lane = 0; lane < 16; lane++) {
            int packed = source[base + 1 + lane] & 0xff;
            output.putFloat(SafetensorsQuantizationSupport.MXFP4_VALUES[packed & 0x0f] * scale);
        }
        for (int lane = 0; lane < 16; lane++) {
            int packed = source[base + 1 + lane] & 0xff;
            output.putFloat(SafetensorsQuantizationSupport.MXFP4_VALUES[packed >>> 4] * scale);
        }
    }

    /** GGML's E8M0-to-F32 conversion, divided by two for the doubled E2M1 codebook. */
    private static float e8m0ToFloatHalf(int exponent) {
        int bits = exponent < 2
                ? 0x00200000 << exponent
                : (exponent - 1) << 23;
        return Float.intBitsToFloat(bits);
    }

    /**
     * Decodes one 64-value GGML NVFP4 block: four UE4M3 sub-block scales followed
     * by 32 packed E2M1 bytes. Each scale covers 16 values; the shared codebook
     * is doubled, so the unsigned E4M3 scale is converted to its half-value.
     */
    private static void dequantizeNVFP4Block(byte[] source, int base, ByteBuffer output)
            throws IOException {
        for (int subBlock = 0; subBlock < 4; subBlock++) {
            int scaleByte = source[base + subBlock] & 0xff;
            float scale = ue4m3ToFloatHalf(scaleByte);
            int quantizedBase = base + 4 + subBlock * 8;
            for (int lane = 0; lane < 8; lane++) {
                int packed = source[quantizedBase + lane] & 0xff;
                output.putFloat(SafetensorsQuantizationSupport.MXFP4_VALUES[packed & 0x0f] * scale);
            }
            for (int lane = 0; lane < 8; lane++) {
                int packed = source[quantizedBase + lane] & 0xff;
                output.putFloat(SafetensorsQuantizationSupport.MXFP4_VALUES[packed >>> 4] * scale);
            }
        }
    }

    /**
     * GGML UE4M3 scale conversion. The stored unsigned E4M3 scale is halved
     * because the shared E2M1 codebook stores doubled values. GGML maps 0 and
     * the reserved 0x7f NaN encoding to zero.
     */
    private static float ue4m3ToFloatHalf(int value) {
        if (value == 0 || value == 0x7f) {
            return 0.0f;
        }
        int exponent = (value >>> 3) & 0x0f;
        int mantissa = value & 0x07;
        float raw = exponent == 0
                ? Math.scalb((float) mantissa, -9)
                : Math.scalb(1.0f + mantissa / 8.0f, exponent - 7);
        return raw * 0.5f;
    }
}
