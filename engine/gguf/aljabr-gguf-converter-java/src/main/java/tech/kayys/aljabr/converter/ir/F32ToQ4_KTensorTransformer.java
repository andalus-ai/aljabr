package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Bounded-memory encoder for the GGML Q4_K 256-value super-block layout. */
final class F32ToQ4_KTensorTransformer implements GgufTensorPayloadTransformer {
    private static final int BLOCK_VALUES = 256;
    private static final int GROUP_VALUES = 32;
    private static final int GROUP_COUNT = BLOCK_VALUES / GROUP_VALUES;
    private static final int SOURCE_BLOCK_BYTES = BLOCK_VALUES * Float.BYTES;
    private static final int TARGET_BLOCK_BYTES = 144;

    @Override
    public long outputLength(long sourceLength, long elements) throws IOException {
        try {
            if (elements % BLOCK_VALUES != 0
                    || sourceLength != Math.multiplyExact(elements, Float.BYTES)) {
                throw new IOException("Q4_K requires F32 input with a multiple of 256 values");
            }
            return Math.multiplyExact(elements / BLOCK_VALUES, TARGET_BLOCK_BYTES);
        } catch (ArithmeticException overflow) {
            throw new IOException("Q4_K tensor payload size overflows", overflow);
        }
    }

    @Override
    public void transform(FileChannel source, long sourceOffset, long sourceLength,
                          FileChannel target) throws IOException {
        if (sourceLength % SOURCE_BLOCK_BYTES != 0) {
            throw new IOException("Q4_K source payload must contain complete 256-value F32 blocks");
        }
        ByteBuffer input = ByteBuffer.allocate(SOURCE_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer output = ByteBuffer.allocate(TARGET_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        float[] values = new float[BLOCK_VALUES];
        int[] levels = new int[BLOCK_VALUES];
        int[] auxiliary = new int[GROUP_VALUES];
        float[] weights = new float[GROUP_VALUES];
        float[] scales = new float[GROUP_COUNT];
        float[] minima = new float[GROUP_COUNT];
        long position = sourceOffset;
        long remaining = sourceLength;
        while (remaining > 0) {
            input.clear();
            readFully(source, input, position);
            input.flip();
            float sumSquares = 0.0f;
            for (int i = 0; i < BLOCK_VALUES; i++) {
                float value = input.getFloat();
                if (!Float.isFinite(value)) {
                    throw new IOException("Q4_K cannot encode NaN or infinite tensor values");
                }
                values[i] = value;
                sumSquares += value * value;
            }

            float averageMagnitude = (float) Math.sqrt(sumSquares / BLOCK_VALUES);
            float maximumScale = 0.0f;
            float maximumMinimum = 0.0f;
            for (int group = 0; group < GROUP_COUNT; group++) {
                int offset = group * GROUP_VALUES;
                float groupSquares = 0.0f;
                for (int i = 0; i < GROUP_VALUES; i++) {
                    float value = values[offset + i];
                    groupSquares += value * value;
                    weights[i] = averageMagnitude + Math.abs(value);
                }
                float groupAverage = (float) Math.sqrt(groupSquares / GROUP_VALUES);
                // quantize_row_q4_K_ref uses each group's RMS (not the block RMS).
                for (int i = 0; i < GROUP_VALUES; i++) {
                    weights[i] = groupAverage + Math.abs(values[offset + i]);
                }
                scales[group] = makeAffineQuants(values, offset, weights, levels, offset,
                        auxiliary, minima, group);
                maximumScale = Math.max(maximumScale, scales[group]);
                maximumMinimum = Math.max(maximumMinimum, minima[group]);
            }

            float inverseScale = maximumScale > 0.0f ? 63.0f / maximumScale : 0.0f;
            float inverseMinimum = maximumMinimum > 0.0f ? 63.0f / maximumMinimum : 0.0f;
            int[] packedScales = new int[GROUP_COUNT];
            int[] packedMinima = new int[GROUP_COUNT];
            for (int group = 0; group < GROUP_COUNT; group++) {
                packedScales[group] = Math.min(63, nearestInt(inverseScale * scales[group]));
                packedMinima[group] = Math.min(63, nearestInt(inverseMinimum * minima[group]));
            }

            short halfScale = Float.floatToFloat16(maximumScale / 63.0f);
            short halfMinimum = Float.floatToFloat16(maximumMinimum / 63.0f);
            float storedScale = Float.float16ToFloat(halfScale);
            float storedMinimum = Float.float16ToFloat(halfMinimum);
            if (!Float.isFinite(storedScale) || !Float.isFinite(storedMinimum)) {
                throw new IOException("Q4_K super-block scale or minimum overflows F16");
            }
            if ((maximumScale > 0.0f && storedScale == 0.0f)
                    || (maximumMinimum > 0.0f && storedMinimum == 0.0f)) {
                throw new IOException("Q4_K super-block scale or minimum underflows F16");
            }

            byte[] scaleBytes = packScaleMins(packedScales, packedMinima);
            for (int group = 0; group < GROUP_COUNT; group++) {
                int scaleCode = packedScales[group];
                int minimumCode = packedMinima[group];
                float d = storedScale * scaleCode;
                if (d == 0.0f) {
                    continue; // Keep the levels produced by make_qkx2_quants.
                }
                float dm = storedMinimum * minimumCode;
                int offset = group * GROUP_VALUES;
                for (int i = 0; i < GROUP_VALUES; i++) {
                    int quantized = nearestInt((values[offset + i] + dm) / d);
                    levels[offset + i] = Math.max(0, Math.min(15, quantized));
                }
            }

            output.clear();
            output.putShort(halfScale);
            output.putShort(halfMinimum);
            output.put(scaleBytes);
            for (int offset = 0; offset < BLOCK_VALUES; offset += 64) {
                for (int i = 0; i < 32; i++) {
                    output.put((byte) (levels[offset + i] | (levels[offset + i + 32] << 4)));
                }
            }
            output.flip();
            writeFully(target, output);
            position += SOURCE_BLOCK_BYTES;
            remaining -= SOURCE_BLOCK_BYTES;
        }
    }

    /** GGML make_qkx2_quants(32, 15, ..., -1, 0.1, 20, false). */
    private static float makeAffineQuants(float[] values, int valueOffset, float[] weights,
                                          int[] levels, int levelOffset, int[] auxiliary,
                                          float[] minima, int group) throws IOException {
        float minimum = values[valueOffset];
        float maximum = values[valueOffset];
        float sumWeights = weights[0];
        float weightedSum = sumWeights * values[valueOffset];
        for (int i = 1; i < GROUP_VALUES; i++) {
            float value = values[valueOffset + i];
            minimum = Math.min(minimum, value);
            maximum = Math.max(maximum, value);
            float weight = weights[i];
            sumWeights += weight;
            weightedSum += weight * value;
        }
        if (minimum > 0.0f) minimum = 0.0f;
        if (maximum == minimum) {
            for (int i = 0; i < GROUP_VALUES; i++) levels[levelOffset + i] = 0;
            minima[group] = -minimum;
            return 0.0f;
        }

        float inverseScale = 15.0f / (maximum - minimum);
        float scale = 1.0f / inverseScale;
        float bestError = 0.0f;
        for (int i = 0; i < GROUP_VALUES; i++) {
            int level = clamp(nearestInt(inverseScale * (values[valueOffset + i] - minimum)), 0, 15);
            levels[levelOffset + i] = level;
            float difference = scale * level + minimum - values[valueOffset + i];
            bestError += weights[i] * difference * difference;
        }

        for (int step = 0; step <= 20; step++) {
            inverseScale = (-1.0f + 0.1f * step + 15.0f) / (maximum - minimum);
            float sumLevel = 0.0f;
            float sumLevelSquared = 0.0f;
            float sumValueLevel = 0.0f;
            for (int i = 0; i < GROUP_VALUES; i++) {
                int level = clamp(nearestInt(inverseScale * (values[valueOffset + i] - minimum)), 0, 15);
                auxiliary[i] = level;
                float weight = weights[i];
                sumLevel += weight * level;
                sumLevelSquared += weight * level * level;
                sumValueLevel += weight * level * values[valueOffset + i];
            }
            float determinant = sumWeights * sumLevelSquared - sumLevel * sumLevel;
            if (determinant > 0.0f) {
                float candidateScale = (sumWeights * sumValueLevel - weightedSum * sumLevel) / determinant;
                float candidateMinimum = (sumLevelSquared * weightedSum - sumLevel * sumValueLevel)
                        / determinant;
                if (candidateMinimum > 0.0f) {
                    candidateMinimum = 0.0f;
                    candidateScale = sumValueLevel / sumLevelSquared;
                }
                float error = 0.0f;
                for (int i = 0; i < GROUP_VALUES; i++) {
                    float difference = candidateScale * auxiliary[i] + candidateMinimum
                            - values[valueOffset + i];
                    error += weights[i] * difference * difference;
                }
                if (error < bestError) {
                    for (int i = 0; i < GROUP_VALUES; i++) {
                        levels[levelOffset + i] = auxiliary[i];
                    }
                    bestError = error;
                    scale = candidateScale;
                    minimum = candidateMinimum;
                }
            }
        }
        minima[group] = -minimum;
        return scale;
    }

    private static byte[] packScaleMins(int[] scales, int[] minima) {
        byte[] packed = new byte[12];
        for (int i = 0; i < 4; i++) {
            packed[i] = (byte) scales[i];
            packed[i + 4] = (byte) minima[i];
        }
        for (int i = 4; i < GROUP_COUNT; i++) {
            packed[i + 4] = (byte) ((scales[i] & 0x0f) | ((minima[i] & 0x0f) << 4));
            packed[i - 4] |= (byte) ((scales[i] >>> 4) << 6);
            packed[i] |= (byte) ((minima[i] >>> 4) << 6);
        }
        return packed;
    }

    private static int nearestInt(float value) throws IOException {
        if (!Float.isFinite(value) || Math.abs(value) > 4_194_303.0f) {
            throw new IOException("Q4_K quantization intermediate is outside GGML nearest_int range");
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
