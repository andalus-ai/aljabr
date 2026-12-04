package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Bounded-memory encoder for the GGML Q6_K 256-value super-block layout. */
final class F32ToQ6_KTensorTransformer implements GgufTensorPayloadTransformer {
    private static final int BLOCK_VALUES = 256;
    private static final int SOURCE_BLOCK_BYTES = BLOCK_VALUES * Float.BYTES;
    private static final int TARGET_BLOCK_BYTES = 210;
    private static final float GROUP_MAX_EPSILON = 1.0e-15f;

    @Override
    public long outputLength(long sourceLength, long elements) throws IOException {
        try {
            if (elements % BLOCK_VALUES != 0
                    || sourceLength != Math.multiplyExact(elements, Float.BYTES)) {
                throw new IOException("Q6_K requires F32 input with a multiple of 256 values");
            }
            return Math.multiplyExact(elements / BLOCK_VALUES, TARGET_BLOCK_BYTES);
        } catch (ArithmeticException overflow) {
            throw new IOException("Q6_K tensor payload size overflows", overflow);
        }
    }

    @Override
    public void transform(FileChannel source, long sourceOffset, long sourceLength,
                          FileChannel target) throws IOException {
        if (sourceLength % SOURCE_BLOCK_BYTES != 0) {
            throw new IOException("Q6_K source payload must contain complete 256-value F32 blocks");
        }
        ByteBuffer input = ByteBuffer.allocate(SOURCE_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer output = ByteBuffer.allocate(TARGET_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        float[] values = new float[BLOCK_VALUES];
        int[] quantized = new int[BLOCK_VALUES];
        float[] groupScales = new float[BLOCK_VALUES / 16];
        long position = sourceOffset;
        long remaining = sourceLength;
        while (remaining > 0) {
            input.clear();
            readFully(source, input, position);
            input.flip();
            for (int i = 0; i < BLOCK_VALUES; i++) {
                float value = input.getFloat();
                if (!Float.isFinite(value)) {
                    throw new IOException("Q6_K cannot encode NaN or infinite tensor values");
                }
                values[i] = value;
            }

            float maximumScale = 0.0f;
            float signedMaximumScale = 0.0f;
            for (int group = 0; group < groupScales.length; group++) {
                float scale = makeGroupQuants(values, group * 16, quantized, group * 16);
                groupScales[group] = scale;
                float absoluteScale = Math.abs(scale);
                if (absoluteScale > maximumScale) {
                    maximumScale = absoluteScale;
                    signedMaximumScale = scale;
                }
            }

            output.clear();
            if (maximumScale < GROUP_MAX_EPSILON) {
                // GGML zeroes the complete block, including all scale and quant bytes.
                for (int i = 0; i < TARGET_BLOCK_BYTES; i++) output.put((byte) 0);
            } else {
                float inverseSuperScale = -128.0f / signedMaximumScale;
                short halfSuperScale = Float.floatToFloat16(1.0f / inverseSuperScale);
                float storedSuperScale = Float.float16ToFloat(halfSuperScale);
                if (!Float.isFinite(storedSuperScale)) {
                    throw new IOException("Q6_K super-block scale overflows F16");
                }
                if (storedSuperScale == 0.0f) {
                    throw new IOException("Q6_K super-block scale underflows F16");
                }

                byte[] scales = new byte[16];
                for (int group = 0; group < groupScales.length; group++) {
                    scales[group] = (byte) Math.min(127,
                            nearestInt(inverseSuperScale * groupScales[group]));
                }

                // Re-quantize against the serialized F16 super-scale and signed group scales.
                for (int group = 0; group < groupScales.length; group++) {
                    float scale = storedSuperScale * scales[group];
                    if (scale == 0.0f) {
                        // make_qx_quants leaves an all-zero group's levels at zero;
                        // GGML skips the re-quantization loop for that group.
                        continue;
                    }
                    for (int i = 0; i < 16; i++) {
                        int q = nearestInt(values[group * 16 + i] / scale);
                        quantized[group * 16 + i] = Math.max(-32, Math.min(31, q)) + 32;
                    }
                }

                byte[] lowBits = new byte[128];
                byte[] highBits = new byte[64];
                for (int offset = 0; offset < BLOCK_VALUES; offset += 128) {
                    int lowOffset = offset / 2;
                    int highOffset = offset / 4;
                    for (int i = 0; i < 32; i++) {
                        int q1 = quantized[offset + i];
                        int q2 = quantized[offset + i + 32];
                        int q3 = quantized[offset + i + 64];
                        int q4 = quantized[offset + i + 96];
                        lowBits[lowOffset + i] = (byte) ((q1 & 0x0f) | ((q3 & 0x0f) << 4));
                        lowBits[lowOffset + 32 + i] = (byte) ((q2 & 0x0f) | ((q4 & 0x0f) << 4));
                        highBits[highOffset + i] = (byte) (((q1 >>> 4) & 0x03)
                                | (((q2 >>> 4) & 0x03) << 2)
                                | (((q3 >>> 4) & 0x03) << 4)
                                | (((q4 >>> 4) & 0x03) << 6));
                    }
                }

                output.put(lowBits);
                output.put(highBits);
                output.put(scales);
                output.putShort(halfSuperScale);
            }
            output.flip();
            writeFully(target, output);
            position += SOURCE_BLOCK_BYTES;
            remaining -= SOURCE_BLOCK_BYTES;
        }
    }

    /** GGML make_qx_quants(16, 32, ..., rmse_type=1, weights=NULL). */
    private static float makeGroupQuants(float[] values, int valueOffset, int[] quantized, int quantizedOffset) throws IOException {
        float signedMaximum = 0.0f;
        float absoluteMaximum = 0.0f;
        for (int i = 0; i < 16; i++) {
            float value = values[valueOffset + i];
            float absolute = Math.abs(value);
            if (absolute > absoluteMaximum) {
                absoluteMaximum = absolute;
                signedMaximum = value;
            }
        }
        if (absoluteMaximum < GROUP_MAX_EPSILON) {
            for (int i = 0; i < 16; i++) quantized[quantizedOffset + i] = 0;
            return 0.0f;
        }

        float inverseScale = -32.0f / signedMaximum;
        float sumLx = 0.0f;
        float sumL2 = 0.0f;
        for (int i = 0; i < 16; i++) {
            float value = values[valueOffset + i];
            int level = clamp(nearestInt(inverseScale * value), -32, 31);
            quantized[quantizedOffset + i] = level + 32;
            float weight = value * value;
            sumLx += weight * value * level;
            sumL2 += weight * level * level;
        }
        float scale = sumL2 == 0.0f ? 0.0f : sumLx / sumL2;
        float best = scale * sumLx;

        for (int step = -9; step <= 9; step++) {
            if (step == 0) continue;
            inverseScale = -(32.0f + 0.1f * step) / signedMaximum;
            sumLx = 0.0f;
            sumL2 = 0.0f;
            for (int i = 0; i < 16; i++) {
                float value = values[valueOffset + i];
                int level = clamp(nearestInt(inverseScale * value), -32, 31);
                float weight = value * value;
                sumLx += weight * value * level;
                sumL2 += weight * level * level;
            }
            if (sumL2 > 0.0f && sumLx * sumLx > best * sumL2) {
                for (int i = 0; i < 16; i++) {
                    int level = clamp(nearestInt(inverseScale * values[valueOffset + i]), -32, 31);
                    quantized[quantizedOffset + i] = level + 32;
                }
                scale = sumLx / sumL2;
                best = scale * sumLx;
            }
        }
        return scale;
    }

    // GGML nearest_int uses the platform's round-to-nearest-even conversion.
    private static int nearestInt(float value) throws IOException {
        if (!Float.isFinite(value) || Math.abs(value) > 4_194_303.0f) {
            throw new IOException("Q6_K quantization intermediate is outside GGML nearest_int range");
        }
        return (int) Math.rint(value);
    }

    private static int clamp(int value, int minimum, int maximum) {
        return Math.max(minimum, Math.min(maximum, value));
    }

    private static void readFully(FileChannel channel, ByteBuffer buffer, long position) throws IOException {
        while (buffer.hasRemaining()) {
            int count = channel.read(buffer, position);
            if (count < 0) throw new IOException("Unexpected end of F32 tensor payload");
            if (count == 0) continue;
            position += count;
        }
    }

    private static void writeFully(FileChannel channel, ByteBuffer buffer) throws IOException {
        while (buffer.hasRemaining()) channel.write(buffer);
    }
}
