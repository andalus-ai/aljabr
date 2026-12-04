package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Bounded-memory encoder for the GGML Q5_K 256-value super-block layout. */
final class F32ToQ5_KTensorTransformer implements GgufTensorPayloadTransformer {
    private static final int BLOCK_VALUES = 256;
    private static final int GROUP_VALUES = 32;
    private static final int GROUP_COUNT = 8;
    private static final int SOURCE_BLOCK_BYTES = BLOCK_VALUES * Float.BYTES;
    private static final int TARGET_BLOCK_BYTES = 176;

    @Override
    public long outputLength(long sourceLength, long elements) throws IOException {
        try {
            if (elements % BLOCK_VALUES != 0
                    || sourceLength != Math.multiplyExact(elements, Float.BYTES)) {
                throw new IOException("Q5_K requires F32 input with a multiple of 256 values");
            }
            return Math.multiplyExact(elements / BLOCK_VALUES, TARGET_BLOCK_BYTES);
        } catch (ArithmeticException overflow) {
            throw new IOException("Q5_K tensor payload size overflows", overflow);
        }
    }

    @Override
    public void transform(FileChannel source, long sourceOffset, long sourceLength,
                          FileChannel target) throws IOException {
        if (sourceLength % SOURCE_BLOCK_BYTES != 0) {
            throw new IOException("Q5_K source payload must contain complete 256-value F32 blocks");
        }
        ByteBuffer input = ByteBuffer.allocate(SOURCE_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer output = ByteBuffer.allocate(TARGET_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        float[] values = new float[BLOCK_VALUES];
        int[] levels = new int[BLOCK_VALUES];
        int[] auxiliary = new int[GROUP_VALUES];
        float[] weights = new float[GROUP_VALUES];
        float[] scales = new float[GROUP_COUNT];
        float[] minima = new float[GROUP_COUNT];
        int[] scaleCodes = new int[GROUP_COUNT];
        int[] minimumCodes = new int[GROUP_COUNT];
        long position = sourceOffset;
        long remaining = sourceLength;

        while (remaining > 0) {
            input.clear();
            readFully(source, input, position);
            input.flip();
            for (int i = 0; i < BLOCK_VALUES; i++) {
                float value = input.getFloat();
                if (!Float.isFinite(value)) {
                    throw new IOException("Q5_K cannot encode NaN or infinite tensor values");
                }
                values[i] = value;
            }

            float maximumScale = 0.0f;
            float maximumMinimum = 0.0f;
            for (int group = 0; group < GROUP_COUNT; group++) {
                int offset = group * GROUP_VALUES;
                float sumSquares = 0.0f;
                for (int i = 0; i < GROUP_VALUES; i++) {
                    float value = values[offset + i];
                    sumSquares += value * value;
                }
                float groupAverage = (float) Math.sqrt(sumSquares / GROUP_VALUES);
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
            for (int group = 0; group < GROUP_COUNT; group++) {
                scaleCodes[group] = Math.min(63, nearestInt(inverseScale * scales[group]));
                minimumCodes[group] = Math.min(63, nearestInt(inverseMinimum * minima[group]));
            }

            short halfScale = Float.floatToFloat16(maximumScale / 63.0f);
            short halfMinimum = Float.floatToFloat16(maximumMinimum / 63.0f);
            float storedScale = Float.float16ToFloat(halfScale);
            float storedMinimum = Float.float16ToFloat(halfMinimum);
            if (!Float.isFinite(storedScale) || !Float.isFinite(storedMinimum)) {
                throw new IOException("Q5_K super-block scale or minimum overflows F16");
            }
            if ((maximumScale > 0.0f && storedScale == 0.0f)
                    || (maximumMinimum > 0.0f && storedMinimum == 0.0f)) {
                throw new IOException("Q5_K super-block scale or minimum underflows F16");
            }

            byte[] packedScales = packScaleMins(scaleCodes, minimumCodes);
            for (int group = 0; group < GROUP_COUNT; group++) {
                float groupScale = storedScale * scaleCodes[group];
                if (groupScale == 0.0f) {
                    continue; // Match GGML: retain the initial group quantization.
                }
                float groupMinimum = storedMinimum * minimumCodes[group];
                int offset = group * GROUP_VALUES;
                for (int i = 0; i < GROUP_VALUES; i++) {
                    int quantized = nearestInt((values[offset + i] + groupMinimum) / groupScale);
                    levels[offset + i] = Math.max(0, Math.min(31, quantized));
                }
            }

            byte[] highBits = new byte[BLOCK_VALUES / 8];
            byte[] lowBits = new byte[BLOCK_VALUES / 2];
            int highMask1 = 1;
            int highMask2 = 2;
            for (int offset = 0; offset < BLOCK_VALUES; offset += 64) {
                int lowOffset = offset / 2;
                for (int i = 0; i < 32; i++) {
                    int first = levels[offset + i];
                    int second = levels[offset + i + 32];
                    if (first > 15) {
                        first -= 16;
                        highBits[i] |= (byte) highMask1;
                    }
                    if (second > 15) {
                        second -= 16;
                        highBits[i] |= (byte) highMask2;
                    }
                    lowBits[lowOffset + i] = (byte) (first | (second << 4));
                }
                highMask1 <<= 2;
                highMask2 <<= 2;
            }

            output.clear();
            output.putShort(halfScale);
            output.putShort(halfMinimum);
            output.put(packedScales);
            output.put(highBits);
            output.put(lowBits);
            output.flip();
            writeFully(target, output);
            position += SOURCE_BLOCK_BYTES;
            remaining -= SOURCE_BLOCK_BYTES;
        }
    }

    /** GGML make_qkx2_quants(32, 31, ..., -0.5, 0.1, 15, false). */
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

        float inverseScale = 31.0f / (maximum - minimum);
        float scale = 1.0f / inverseScale;
        float bestError = 0.0f;
        for (int i = 0; i < GROUP_VALUES; i++) {
            int level = clamp(nearestInt(inverseScale * (values[valueOffset + i] - minimum)), 0, 31);
            levels[levelOffset + i] = level;
            float difference = scale * level + minimum - values[valueOffset + i];
            bestError += weights[i] * difference * difference;
        }

        for (int step = 0; step <= 15; step++) {
            inverseScale = (-0.5f + 0.1f * step + 31.0f) / (maximum - minimum);
            float sumLevel = 0.0f;
            float sumLevelSquared = 0.0f;
            float sumValueLevel = 0.0f;
            for (int i = 0; i < GROUP_VALUES; i++) {
                int level = clamp(nearestInt(inverseScale * (values[valueOffset + i] - minimum)), 0, 31);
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
            throw new IOException("Q5_K quantization intermediate is outside GGML nearest_int range");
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
