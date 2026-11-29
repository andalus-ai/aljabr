package tech.kayys.aljabr.converter.ir;

import java.nio.ByteBuffer;

/** Focused SafetensorsKQuantizationDecoder GGML block decoders used by the Safetensors adapter. */
final class SafetensorsKQuantizationDecoder {
    private SafetensorsKQuantizationDecoder() { }

static void decode(String type, byte[] source, int base, ByteBuffer values, int blockIndex) {
        switch (type) {
            case "Q2_K" -> dequantizeQ2KBlock(source, base, values, blockIndex);
            case "Q3_K" -> dequantizeQ3KBlock(source, base, values, blockIndex);
            case "Q4_K" -> dequantizeQ4KBlock(source, base, values, blockIndex);
            case "Q5_K" -> dequantizeQ5KBlock(source, base, values, blockIndex);
            case "Q6_K" -> dequantizeQ6KBlock(source, base, values, blockIndex);
            default -> throw new IllegalArgumentException("Unsupported K-quant type: " + type);
        }
    }

    /**
     * GGML block_q2_K layout: scales[16], qs[64], fp16 d, fp16 dmin.
     * Four 2-bit planes are unpacked into sequential groups of 32 values.
     */
    private static void dequantizeQ2KBlock(byte[] source, int base, ByteBuffer output, int blockIndex) {
        float d = SafetensorsQuantizationSupport.halfToFloat(source[base + 80] & 0xff, source[base + 81] & 0xff);
        float min = SafetensorsQuantizationSupport.halfToFloat(source[base + 82] & 0xff, source[base + 83] & 0xff);
        int outputBase = blockIndex * 256;
        for (int half = 0; half < 2; half++) {
            int scaleBase = base + half * 8;
            int quantizedBase = base + 16 + half * 32;
            for (int plane = 0; plane < 4; plane++) {
                int shift = plane * 2;
                int outputGroup = outputBase + half * 128 + plane * 32;
                writeQ2KGroup(source, quantizedBase, scaleBase + plane * 2,
                        shift, d, min, output, outputGroup);
                writeQ2KGroup(source, quantizedBase + 16, scaleBase + plane * 2 + 1,
                        shift, d, min, output, outputGroup + 16);
            }
        }
    }

    private static void writeQ2KGroup(
            byte[] source, int quantizedOffset, int scaleOffset, int shift,
            float d, float min, ByteBuffer output, int outputOffset) {
        int scale = source[scaleOffset] & 0xff;
        float dl = d * (scale & 0x0f);
        float ml = min * (scale >>> 4);
        for (int i = 0; i < 16; i++) {
            int quantized = ((source[quantizedOffset + i] & 0xff) >>> shift) & 0x03;
            output.putFloat((outputOffset + i) * Float.BYTES, dl * quantized - ml);
        }
    }

    /**
     * GGML block_q3_K layout: hmask[32], qs[64], scales[12], fp16 d.
     * The 12 packed scale bytes encode sixteen signed 6-bit subgroup scales.
     */
    private static void dequantizeQ3KBlock(byte[] source, int base, ByteBuffer output, int blockIndex) {
        int hmaskOffset = base;
        int quantizedOffset = base + 32;
        int scalesOffset = base + 96;
        float d = SafetensorsQuantizationSupport.halfToFloat(source[base + 108] & 0xff, source[base + 109] & 0xff);
        int[] scales = unpackQ3KScales(source, scalesOffset);
        int outputBase = blockIndex * 256;

        for (int half = 0; half < 2; half++) {
            int qBase = quantizedOffset + half * 32;
            int hBase = hmaskOffset + half * 16;
            for (int plane = 0; plane < 4; plane++) {
                int shift = plane * 2;
                int mask = 1 << plane;
                for (int lane = 0; lane < 2; lane++) {
                    int scaleIndex = half * 8 + plane * 2 + lane;
                    float scale = d * (scales[scaleIndex] - 32);
                    int qLane = qBase + lane * 16;
                    int out = outputBase + half * 128 + plane * 32 + lane * 16;
                    for (int i = 0; i < 16; i++) {
                        int low = ((source[qLane + i] & 0xff) >>> shift) & 0x03;
                        int highMask = source[hBase + lane * 16 + i] & 0xff;
                        int signedQuant = low - ((highMask & mask) != 0 ? 0 : 4);
                        output.putFloat((out + i) * Float.BYTES, scale * signedQuant);
                    }
                }
            }
        }
    }

    private static int[] unpackQ3KScales(byte[] source, int offset) {
        int[] scales = new int[16];
        for (int i = 0; i < 4; i++) {
            int packedLow = source[offset + i] & 0xff;
            int packedHigh = source[offset + i + 4] & 0xff;
            int packedTop = source[offset + i + 8] & 0xff;
            scales[i] = (packedLow & 0x0f) | ((packedTop & 0x03) << 4);
            scales[i + 4] = (packedHigh & 0x0f) | (((packedTop >>> 2) & 0x03) << 4);
            scales[i + 8] = ((packedLow >>> 4) & 0x0f) | (((packedTop >>> 4) & 0x03) << 4);
            scales[i + 12] = ((packedHigh >>> 4) & 0x0f) | (((packedTop >>> 6) & 0x03) << 4);
        }
        return scales;
    }

    /**
     * GGML block_q4_K layout: fp16 d, fp16 dmin, scales[12], qs[128].
     * Eight 32-value groups use unsigned 4-bit values and independent 6-bit
     * scale/minimum factors. GGML emits each pair of groups from low/high nibbles.
     */
    private static void dequantizeQ4KBlock(byte[] source, int base, ByteBuffer output, int blockIndex) {
        float d = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        float dmin = SafetensorsQuantizationSupport.halfToFloat(source[base + 2] & 0xff, source[base + 3] & 0xff);
        int[] scales = new int[8];
        int[] mins = new int[8];
        unpackQ4KScalesAndMins(source, base + 4, scales, mins);

        int outputBase = blockIndex * 256;
        int quantizedBase = base + 16;
        for (int iteration = 0; iteration < 4; iteration++) {
            int firstGroup = iteration * 2;
            float firstScale = d * scales[firstGroup];
            float firstMin = dmin * mins[firstGroup];
            float secondScale = d * scales[firstGroup + 1];
            float secondMin = dmin * mins[firstGroup + 1];
            int quantizedOffset = quantizedBase + iteration * 32;
            int outputOffset = outputBase + iteration * 64;

            for (int i = 0; i < 32; i++) {
                int packed = source[quantizedOffset + i] & 0xff;
                output.putFloat((outputOffset + i) * Float.BYTES,
                        firstScale * (packed & 0x0f) - firstMin);
                output.putFloat((outputOffset + 32 + i) * Float.BYTES,
                        secondScale * (packed >>> 4) - secondMin);
            }
        }
    }

    /**
     * Unpacks GGML get_scale_min_k4's eight 6-bit scales and eight 6-bit minima.
     */
    private static void unpackQ4KScalesAndMins(
            byte[] source, int offset, int[] scales, int[] mins) {
        for (int i = 0; i < 4; i++) {
            int scaleLow = source[offset + i] & 0xff;
            int minLow = source[offset + i + 4] & 0xff;
            int packedHigh = source[offset + i + 8] & 0xff;

            scales[i] = scaleLow & 0x3f;
            mins[i] = minLow & 0x3f;
            scales[i + 4] = (packedHigh & 0x0f) | ((scaleLow >>> 6) << 4);
            mins[i + 4] = ((packedHigh >>> 4) & 0x0f) | ((minLow >>> 6) << 4);
        }
    }

    /**
     * GGML block_q5_K layout: fp16 d, fp16 dmin, scales[12], qh[32], qs[128].
     * The high-bit plane is shared by four 64-value segments; each segment
     * selects a different two-bit pair from each qh byte.
     */
    private static void dequantizeQ5KBlock(byte[] source, int base, ByteBuffer output, int blockIndex) {
        float d = SafetensorsQuantizationSupport.halfToFloat(source[base] & 0xff, source[base + 1] & 0xff);
        float dmin = SafetensorsQuantizationSupport.halfToFloat(source[base + 2] & 0xff, source[base + 3] & 0xff);
        int[] scales = new int[8];
        int[] mins = new int[8];
        unpackQ4KScalesAndMins(source, base + 4, scales, mins);

        int highBitsOffset = base + 16;
        int quantizedOffset = base + 48;
        int outputBase = blockIndex * 256;
        for (int segment = 0; segment < 4; segment++) {
            int lowMask = 1 << (segment * 2);
            int highMask = 2 << (segment * 2);
            int firstGroup = segment * 2;
            float firstScale = d * scales[firstGroup];
            float firstMin = dmin * mins[firstGroup];
            float secondScale = d * scales[firstGroup + 1];
            float secondMin = dmin * mins[firstGroup + 1];
            int qOffset = quantizedOffset + segment * 32;
            int outputOffset = outputBase + segment * 64;

            for (int i = 0; i < 32; i++) {
                int packed = source[qOffset + i] & 0xff;
                int high = source[highBitsOffset + i] & 0xff;
                int lowValue = (packed & 0x0f) | ((high & lowMask) != 0 ? 16 : 0);
                int highValue = (packed >>> 4) | ((high & highMask) != 0 ? 16 : 0);
                output.putFloat((outputOffset + i) * Float.BYTES,
                        firstScale * lowValue - firstMin);
                output.putFloat((outputOffset + 32 + i) * Float.BYTES,
                        secondScale * highValue - secondMin);
            }
        }
    }

    /**
     * GGML block_q6_K layout: ql[128], qh[64], scales[16], fp16 d.
     * Each 128-value half stores four interleaved 32-value lanes.
     */
    private static void dequantizeQ6KBlock(byte[] source, int base, ByteBuffer output, int blockIndex) {
        float d = SafetensorsQuantizationSupport.halfToFloat(source[base + 208] & 0xff, source[base + 209] & 0xff);
        int outputBase = blockIndex * 256;
        for (int half = 0; half < 2; half++) {
            int qlBase = base + half * 64;
            int qhBase = base + 128 + half * 32;
            int scaleBase = base + 192 + half * 8;
            for (int lane = 0; lane < 32; lane++) {
                int packedHigh = source[qhBase + lane] & 0xff;
                int scaleGroup = lane / 16;
                int low0 = source[qlBase + lane] & 0xff;
                int low1 = source[qlBase + lane + 32] & 0xff;
                int q1 = (low0 & 0x0f) | ((packedHigh & 0x03) << 4);
                int q2 = (low1 & 0x0f) | (((packedHigh >>> 2) & 0x03) << 4);
                int q3 = (low0 >>> 4) | (((packedHigh >>> 4) & 0x03) << 4);
                int q4 = (low1 >>> 4) | (((packedHigh >>> 6) & 0x03) << 4);
                putQ6Value(output, outputBase + lane, d, source[scaleBase + scaleGroup], q1);
                putQ6Value(output, outputBase + lane + 32, d, source[scaleBase + scaleGroup + 2], q2);
                putQ6Value(output, outputBase + lane + 64, d, source[scaleBase + scaleGroup + 4], q3);
                putQ6Value(output, outputBase + lane + 96, d, source[scaleBase + scaleGroup + 6], q4);
            }
        }
    }

    private static void putQ6Value(ByteBuffer output, int index, float d, byte scale, int quantized) {
        output.putFloat(index * Float.BYTES, d * scale * (quantized - 32));
    }
}
