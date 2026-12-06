package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Bounded-memory encoder for the GGML Q3_K 256-value super-block layout. */
final class F32ToQ3_KTensorTransformer implements GgufTensorPayloadTransformer {
    private static final int BLOCK_VALUES = 256;
    private static final int GROUP_VALUES = 16;
    private static final int GROUP_COUNT = 16;
    private static final int SOURCE_BLOCK_BYTES = BLOCK_VALUES * Float.BYTES;
    private static final int TARGET_BLOCK_BYTES = 110;
    private static final float GROUP_MAX_EPSILON = 1.0e-15f;

    @Override
    public long outputLength(long sourceLength, long elements) throws IOException {
        try {
            if (elements % BLOCK_VALUES != 0
                    || sourceLength != Math.multiplyExact(elements, Float.BYTES)) {
                throw new IOException("Q3_K requires F32 input with a multiple of 256 values");
            }
            return Math.multiplyExact(elements / BLOCK_VALUES, TARGET_BLOCK_BYTES);
        } catch (ArithmeticException overflow) {
            throw new IOException("Q3_K tensor payload size overflows", overflow);
        }
    }

    @Override
    public void transform(FileChannel source, long sourceOffset, long sourceLength,
                          FileChannel target) throws IOException {
        if (sourceLength % SOURCE_BLOCK_BYTES != 0) {
            throw new IOException("Q3_K source payload must contain complete 256-value F32 blocks");
        }
        ByteBuffer input = ByteBuffer.allocate(SOURCE_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer output = ByteBuffer.allocate(TARGET_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        float[] values = new float[BLOCK_VALUES];
        int[] levels = new int[BLOCK_VALUES];
        float[] scales = new float[GROUP_COUNT];
        long position = sourceOffset;
        long remaining = sourceLength;

        while (remaining > 0) {
            input.clear();
            readFully(source, input, position);
            input.flip();
            for (int i = 0; i < BLOCK_VALUES; i++) {
                float value = input.getFloat();
                if (!Float.isFinite(value)) {
                    throw new IOException("Q3_K cannot encode NaN or infinite tensor values");
                }
                values[i] = value;
            }

            float maximumScale = 0.0f;
            for (int group = 0; group < GROUP_COUNT; group++) {
                int offset = group * GROUP_VALUES;
                scales[group] = makeQ3Quants(values, offset, levels, offset);
                if (Math.abs(scales[group]) > Math.abs(maximumScale)) {
                    maximumScale = scales[group];
                }
            }

            byte[] packedScales = new byte[12];
            short halfScale;
            if (maximumScale != 0.0f) {
                float inverseScale = -32.0f / maximumScale;
                for (int group = 0; group < GROUP_COUNT; group++) {
                    int code = clamp(nearestInt(inverseScale * scales[group]), -32, 31) + 32;
                    if (group < 8) {
                        packedScales[group] = (byte) (code & 0x0f);
                    } else {
                        packedScales[group - 8] |= (byte) ((code & 0x0f) << 4);
                    }
                    packedScales[group % 4 + 8] |= (byte) ((code >>> 4) << (2 * (group / 4)));
                }
                halfScale = Float.floatToFloat16(1.0f / inverseScale);
                float storedScale = Float.float16ToFloat(halfScale);
                if (!Float.isFinite(storedScale) || storedScale == 0.0f) {
                    throw new IOException("Q3_K super-block scale overflows or underflows F16");
                }

                for (int group = 0; group < GROUP_COUNT; group++) {
                    int code = (group < 8 ? packedScales[group] & 0x0f
                            : (packedScales[group - 8] >>> 4) & 0x0f)
                            | (((packedScales[8 + group % 4] >>> (2 * (group / 4))) & 0x03) << 4);
                    int signedScale = code - 32;
                    float groupScale = storedScale * signedScale;
                    if (groupScale == 0.0f) {
                        continue; // GGML retains the first-pass group levels for zero scales.
                    }
                    int offset = group * GROUP_VALUES;
                    for (int i = 0; i < GROUP_VALUES; i++) {
                        int quantized = clamp(nearestInt(values[offset + i] / groupScale), -4, 3);
                        levels[offset + i] = quantized + 4;
                    }
                }
            } else {
                halfScale = Float.floatToFloat16(0.0f);
                // All-zero blocks already have zero levels.
            }

            byte[] highMask = new byte[BLOCK_VALUES / 8];
            byte[] lowQuants = new byte[BLOCK_VALUES / 4];
            for (int i = 0; i < BLOCK_VALUES; i++) {
                int level = levels[i];
                if (level > 3) {
                    highMask[i % 32] |= (byte) (1 << (i / 32));
                    level -= 4;
                }
                levels[i] = level;
            }
            for (int offset = 0; offset < BLOCK_VALUES; offset += 128) {
                int packedOffset = offset / 4;
                for (int i = 0; i < 32; i++) {
                    lowQuants[packedOffset + i] = (byte) (levels[offset + i]
                            | (levels[offset + i + 32] << 2)
                            | (levels[offset + i + 64] << 4)
                            | (levels[offset + i + 96] << 6));
                }
            }

            output.clear();
            output.put(highMask);
            output.put(lowQuants);
            output.put(packedScales);
            output.putShort(halfScale);
            output.flip();
            writeFully(target, output);
            position += SOURCE_BLOCK_BYTES;
            remaining -= SOURCE_BLOCK_BYTES;
        }
    }

    /** Port of GGML make_q3_quants(16, 4, ..., true), including its five RMSE refinements. */
    private static float makeQ3Quants(float[] values, int valueOffset, int[] levels, int levelOffset)
            throws IOException {
        float maximum = 0.0f;
        float absoluteMaximum = 0.0f;
        for (int i = 0; i < GROUP_VALUES; i++) {
            float value = values[valueOffset + i];
            float absolute = Math.abs(value);
            if (absolute > absoluteMaximum) {
                absoluteMaximum = absolute;
                maximum = value;
            }
        }
        if (absoluteMaximum < GROUP_MAX_EPSILON) {
            for (int i = 0; i < GROUP_VALUES; i++) levels[levelOffset + i] = 0;
            return 0.0f;
        }

        float inverseScale = -4.0f / maximum;
        float sumLevelValue = 0.0f;
        float sumLevelSquared = 0.0f;
        for (int i = 0; i < GROUP_VALUES; i++) {
            float value = values[valueOffset + i];
            int level = clamp(nearestInt(inverseScale * value), -4, 3);
            levels[levelOffset + i] = level;
            float weight = value * value;
            sumLevelValue += weight * value * level;
            sumLevelSquared += weight * level * level;
        }

        for (int attempt = 0; attempt < 5; attempt++) {
            int changed = 0;
            for (int i = 0; i < GROUP_VALUES; i++) {
                float value = values[valueOffset + i];
                float weight = value * value;
                int current = levels[levelOffset + i];
                float remainingProduct = sumLevelValue - weight * value * current;
                if (remainingProduct > 0.0f) {
                    float remainingSquares = sumLevelSquared - weight * current * current;
                    int candidate = clamp(nearestInt(value * remainingSquares / remainingProduct), -4, 3);
                    if (candidate != current) {
                        float candidateProduct = remainingProduct + weight * value * candidate;
                        float candidateSquares = remainingSquares + weight * candidate * candidate;
                        if (candidateSquares > 0.0f
                                && candidateProduct * candidateProduct * sumLevelSquared
                                > sumLevelValue * sumLevelValue * candidateSquares) {
                            levels[levelOffset + i] = candidate;
                            sumLevelValue = candidateProduct;
                            sumLevelSquared = candidateSquares;
                            changed++;
                        }
                    }
                }
            }
            if (changed == 0) break;
        }

        for (int i = 0; i < GROUP_VALUES; i++) levels[levelOffset + i] += 4;
        return sumLevelSquared > 0.0f ? sumLevelValue / sumLevelSquared : 0.0f;
    }

    private static int nearestInt(float value) throws IOException {
        if (!Float.isFinite(value) || Math.abs(value) > 4_194_303.0f) {
            throw new IOException("Q3_K quantization intermediate is outside GGML nearest_int range");
        }
        // Match GGML's float32 magic-constant rounding, including tie behavior.
        int roundedBits = Float.floatToRawIntBits(value + 12_582_912.0f);
        return (roundedBits & 0x007fffff) - 0x00400000;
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
