package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Bounded-memory encoder for the GGML Q2_K 256-value super-block layout. */
final class F32ToQ2_KTensorTransformer implements GgufTensorPayloadTransformer {
    private static final int BLOCK_VALUES = 256;
    private static final int GROUP_VALUES = 16;
    private static final int GROUP_COUNT = 16;
    private static final int SOURCE_BLOCK_BYTES = BLOCK_VALUES * Float.BYTES;
    private static final int TARGET_BLOCK_BYTES = 84;
    private static final float Q2_SCALE_LEVELS = 15.0f;

    @Override
    public long outputLength(long sourceLength, long elements) throws IOException {
        try {
            if (elements % BLOCK_VALUES != 0
                    || sourceLength != Math.multiplyExact(elements, Float.BYTES)) {
                throw new IOException("Q2_K requires F32 input with a multiple of 256 values");
            }
            return Math.multiplyExact(elements / BLOCK_VALUES, TARGET_BLOCK_BYTES);
        } catch (ArithmeticException overflow) {
            throw new IOException("Q2_K tensor payload size overflows", overflow);
        }
    }

    @Override
    public void transform(FileChannel source, long sourceOffset, long sourceLength,
                          FileChannel target) throws IOException {
        if (sourceLength % SOURCE_BLOCK_BYTES != 0) {
            throw new IOException("Q2_K source payload must contain complete 256-value F32 blocks");
        }
        ByteBuffer input = ByteBuffer.allocate(SOURCE_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer output = ByteBuffer.allocate(TARGET_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        float[] values = new float[BLOCK_VALUES];
        int[] levels = new int[BLOCK_VALUES];
        float[] scales = new float[GROUP_COUNT];
        float[] minima = new float[GROUP_COUNT];
        float[] groupWeights = new float[GROUP_VALUES];
        int[] candidateLevels = new int[GROUP_VALUES];
        long position = sourceOffset;
        long remaining = sourceLength;

        while (remaining > 0) {
            input.clear();
            readFully(source, input, position);
            input.flip();
            for (int i = 0; i < BLOCK_VALUES; i++) {
                float value = input.getFloat();
                if (!Float.isFinite(value)) {
                    throw new IOException("Q2_K cannot encode NaN or infinite tensor values");
                }
                values[i] = value;
            }

            float maximumScale = 0.0f;
            float maximumMinimum = 0.0f;
            for (int group = 0; group < GROUP_COUNT; group++) {
                int offset = group * GROUP_VALUES;
                scales[group] = makeAffineQuants(values, offset, levels, offset, minima, group,
                        groupWeights, candidateLevels);
                maximumScale = Math.max(maximumScale, scales[group]);
                maximumMinimum = Math.max(maximumMinimum, minima[group]);
            }

            byte[] packedScales = new byte[GROUP_COUNT];
            short halfScale;
            short halfMinimum;
            if (maximumScale > 0.0f) {
                float inverseScale = Q2_SCALE_LEVELS / maximumScale;
                for (int group = 0; group < GROUP_COUNT; group++) {
                    packedScales[group] = (byte) clamp(nearestInt(inverseScale * scales[group]), 0, 15);
                }
                halfScale = Float.floatToFloat16(maximumScale / Q2_SCALE_LEVELS);
            } else {
                halfScale = Float.floatToFloat16(0.0f);
            }

            if (maximumMinimum > 0.0f) {
                float inverseMinimum = Q2_SCALE_LEVELS / maximumMinimum;
                for (int group = 0; group < GROUP_COUNT; group++) {
                    int quantizedMinimum = clamp(nearestInt(inverseMinimum * minima[group]), 0, 15);
                    packedScales[group] |= (byte) (quantizedMinimum << 4);
                }
                halfMinimum = Float.floatToFloat16(maximumMinimum / Q2_SCALE_LEVELS);
            } else {
                halfMinimum = Float.floatToFloat16(0.0f);
            }

            float storedScale = Float.float16ToFloat(halfScale);
            float storedMinimum = Float.float16ToFloat(halfMinimum);
            if (!Float.isFinite(storedScale) || !Float.isFinite(storedMinimum)) {
                throw new IOException("Q2_K super-block scale or minimum overflows F16");
            }
            for (int group = 0; group < GROUP_COUNT; group++) {
                int metadata = packedScales[group] & 0xff;
                float groupScale = storedScale * (metadata & 0x0f);
                if (groupScale == 0.0f) {
                    continue; // GGML retains the initial affine levels when a group scale is zero.
                }
                float groupMinimum = storedMinimum * (metadata >>> 4);
                int offset = group * GROUP_VALUES;
                for (int i = 0; i < GROUP_VALUES; i++) {
                    int quantized = nearestInt((values[offset + i] + groupMinimum) / groupScale);
                    levels[offset + i] = clamp(quantized, 0, 3);
                }
            }

            byte[] lowQuants = new byte[BLOCK_VALUES / 4];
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
            output.putShort(halfScale);
            output.putShort(halfMinimum);
            output.put(packedScales);
            output.put(lowQuants);
            output.flip();
            writeFully(target, output);
            position += SOURCE_BLOCK_BYTES;
            remaining -= SOURCE_BLOCK_BYTES;
        }
    }

    /** Port of GGML make_qkx2_quants(16, 3, ..., -0.5, 0.1, 15, true). */
    private static float makeAffineQuants(float[] values, int valueOffset, int[] levels, int levelOffset,
                                          float[] minima, int minimumOffset, float[] weights, int[] candidates) throws IOException {
        float minimum = values[valueOffset];
        float maximum = values[valueOffset];
        float sumWeight = Math.abs(values[valueOffset]);
        float sumWeightedValue = sumWeight * values[valueOffset];
        for (int i = 0; i < GROUP_VALUES; i++) {
            float value = values[valueOffset + i];
            weights[i] = Math.abs(value);
            if (value < minimum) minimum = value;
            if (value > maximum) maximum = value;
            if (i > 0) {
                sumWeight += weights[i];
                sumWeightedValue += weights[i] * value;
            }
        }
        if (minimum > 0.0f) minimum = 0.0f;
        if (maximum == minimum) {
            for (int i = 0; i < GROUP_VALUES; i++) levels[levelOffset + i] = 0;
            minima[minimumOffset] = -minimum;
            return 0.0f;
        }

        float inverseScale = 3.0f / (maximum - minimum);
        float scale = 1.0f / inverseScale;
        float bestError = 0.0f;
        for (int i = 0; i < GROUP_VALUES; i++) {
            int quantized = clamp(nearestInt(inverseScale * (values[valueOffset + i] - minimum)), 0, 3);
            levels[levelOffset + i] = quantized;
            float difference = scale * quantized + minimum - values[valueOffset + i];
            bestError += weights[i] * Math.abs(difference);
        }

        for (int step = 0; step <= 15; step++) {
            inverseScale = (-0.5f + 0.1f * step + 3.0f) / (maximum - minimum);
            float sumLevel = 0.0f;
            float sumLevelSquared = 0.0f;
            float sumWeightedLevelValue = 0.0f;
            for (int i = 0; i < GROUP_VALUES; i++) {
                int quantized = clamp(nearestInt(inverseScale * (values[valueOffset + i] - minimum)), 0, 3);
                candidates[i] = quantized;
                float weight = weights[i];
                sumLevel += weight * quantized;
                sumLevelSquared += weight * quantized * quantized;
                sumWeightedLevelValue += weight * quantized * values[valueOffset + i];
            }

            float denominator = sumWeight * sumLevelSquared - sumLevel * sumLevel;
            if (denominator > 0.0f) {
                float candidateScale = (sumWeight * sumWeightedLevelValue
                        - sumWeightedValue * sumLevel) / denominator;
                float candidateMinimum = (sumLevelSquared * sumWeightedValue
                        - sumLevel * sumWeightedLevelValue) / denominator;
                if (candidateMinimum > 0.0f) {
                    candidateMinimum = 0.0f;
                    candidateScale = sumWeightedLevelValue / sumLevelSquared;
                }
                float error = 0.0f;
                for (int i = 0; i < GROUP_VALUES; i++) {
                    float difference = candidateScale * candidates[i] + candidateMinimum
                            - values[valueOffset + i];
                    error += weights[i] * Math.abs(difference);
                }
                if (error < bestError) {
                    for (int i = 0; i < GROUP_VALUES; i++) {
                        levels[levelOffset + i] = candidates[i];
                    }
                    bestError = error;
                    scale = candidateScale;
                    minimum = candidateMinimum;
                }
            }
        }

        minima[minimumOffset] = -minimum;
        if (!Float.isFinite(scale) || !Float.isFinite(minima[minimumOffset])) {
            throw new IOException("Q2_K affine quantization produced a non-finite group scale");
        }
        return scale;
    }

    private static int nearestInt(float value) throws IOException {
        if (!Float.isFinite(value) || Math.abs(value) > 4_194_303.0f) {
            throw new IOException("Q2_K quantization intermediate is outside GGML nearest_int range");
        }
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
