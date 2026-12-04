package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Byte-level checks against quantize_row_q5_K_ref at the pinned GGML revision. */
class F32ToQ5_KTensorTransformerTest {
    private static final String REFERENCE =
            "https://github.com/ggml-org/llama.cpp/blob/a274a3948fa5c917d54a3f28fe8af74bca513688/ggml/src/ggml-quants.c";

    @TempDir
    Path temporaryDirectory;

    @Test
    void matchesGgmlReferenceForMultipleSuperBlocksAndSourceOffset() throws Exception {
        float[] values = new float[512];
        Random random = new Random(0x514b35L);
        for (int i = 0; i < values.length; i++) {
            values[i] = i < 32 ? 0.0f
                    : (random.nextFloat() - 0.5f) * (i < 256 ? 41.0f : 0.007f);
        }
        assertMatchesReference(values, "q5-k-random", 19L);
    }

    @Test
    void matchesGgmlReferenceForConstantAndZeroGroups() throws Exception {
        float[] values = new float[256];
        for (int i = 0; i < 32; i++) values[i] = 0.0f;
        for (int i = 32; i < 64; i++) values[i] = 4.25f;
        for (int i = 64; i < 256; i++) values[i] = (i % 11) * -0.375f;
        assertMatchesReference(values, "q5-k-constant-groups", 0L);
        assertMatchesReference(new float[256], "q5-k-zero", 0L);
    }

    @Test
    void rejectsNonFiniteValuesAndIncompleteSuperBlocks() throws Exception {
        Path source = temporaryDirectory.resolve("q5-k-invalid-source.bin");
        Path target = temporaryDirectory.resolve("q5-k-invalid-target.bin");
        ByteBuffer values = ByteBuffer.allocate(256 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        values.putFloat(Float.POSITIVE_INFINITY);
        for (int i = 1; i < 256; i++) values.putFloat(0.0f);
        Files.write(source, values.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ5_KTensorTransformer().transform(input, 0, values.capacity(), output));
        }
        assertThrows(IOException.class,
                () -> new F32ToQ5_KTensorTransformer().outputLength(255L * Float.BYTES, 255L));
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ5_KTensorTransformer().transform(input, 0, 255L * Float.BYTES, output));
        }
    }

    private void assertMatchesReference(float[] values, String name, long prefixBytes) throws Exception {
        Path source = temporaryDirectory.resolve(name + "-source.bin");
        Path target = temporaryDirectory.resolve(name + "-target.bin");
        ByteBuffer bytes = ByteBuffer.allocate(Math.toIntExact(prefixBytes) + values.length * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < prefixBytes; i++) bytes.put((byte) (i * 17));
        for (float value : values) bytes.putFloat(value);
        Files.write(source, bytes.array());

        F32ToQ5_KTensorTransformer transformer = new F32ToQ5_KTensorTransformer();
        assertEquals(values.length / 256L * 176L,
                transformer.outputLength(values.length * Float.BYTES, values.length));
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            transformer.transform(input, prefixBytes, values.length * Float.BYTES, output);
        }
        assertArrayEquals(ggmlReference(values), Files.readAllBytes(target), REFERENCE);
    }

    private static byte[] ggmlReference(float[] values) {
        ByteBuffer output = ByteBuffer.allocate(values.length / 256 * 176).order(ByteOrder.LITTLE_ENDIAN);
        for (int block = 0; block < values.length / 256; block++) {
            float[] x = new float[256];
            System.arraycopy(values, block * 256, x, 0, 256);
            int[] levels = new int[256];
            int[] auxiliary = new int[32];
            float[] weights = new float[32];
            float[] scales = new float[8];
            float[] minima = new float[8];
            float maxScale = 0.0f;
            float maxMinimum = 0.0f;
            for (int group = 0; group < 8; group++) {
                int offset = group * 32;
                float sumSquares = 0.0f;
                for (int i = 0; i < 32; i++) sumSquares += x[offset + i] * x[offset + i];
                float average = (float) Math.sqrt(sumSquares / 32.0f);
                for (int i = 0; i < 32; i++) weights[i] = average + Math.abs(x[offset + i]);
                scales[group] = makeQkx2(x, offset, weights, levels, offset, auxiliary, minima, group);
                maxScale = Math.max(maxScale, scales[group]);
                maxMinimum = Math.max(maxMinimum, minima[group]);
            }

            float invScale = maxScale > 0.0f ? 63.0f / maxScale : 0.0f;
            float invMinimum = maxMinimum > 0.0f ? 63.0f / maxMinimum : 0.0f;
            int[] scaleCodes = new int[8];
            int[] minimumCodes = new int[8];
            for (int group = 0; group < 8; group++) {
                scaleCodes[group] = Math.min(63, nearest(invScale * scales[group]));
                minimumCodes[group] = Math.min(63, nearest(invMinimum * minima[group]));
            }
            short d = Float.floatToFloat16(maxScale / 63.0f);
            short dmin = Float.floatToFloat16(maxMinimum / 63.0f);
            float storedD = Float.float16ToFloat(d);
            float storedDmin = Float.float16ToFloat(dmin);
            byte[] packedScales = packScales(scaleCodes, minimumCodes);
            for (int group = 0; group < 8; group++) {
                float groupScale = storedD * scaleCodes[group];
                if (groupScale == 0.0f) continue;
                float groupMinimum = storedDmin * minimumCodes[group];
                for (int i = 0; i < 32; i++) {
                    levels[group * 32 + i] = clamp(nearest(
                            (x[group * 32 + i] + groupMinimum) / groupScale), 0, 31);
                }
            }

            byte[] high = new byte[32];
            byte[] low = new byte[128];
            int mask1 = 1, mask2 = 2;
            for (int offset = 0; offset < 256; offset += 64) {
                for (int i = 0; i < 32; i++) {
                    int first = levels[offset + i];
                    int second = levels[offset + i + 32];
                    if (first > 15) { first -= 16; high[i] |= (byte) mask1; }
                    if (second > 15) { second -= 16; high[i] |= (byte) mask2; }
                    low[offset / 2 + i] = (byte) (first | (second << 4));
                }
                mask1 <<= 2;
                mask2 <<= 2;
            }

            output.putShort(d);
            output.putShort(dmin);
            output.put(packedScales);
            output.put(high);
            output.put(low);
        }
        return output.array();
    }

    private static float makeQkx2(float[] x, int offset, float[] weights, int[] levels,
                                  int levelOffset, int[] auxiliary, float[] minima, int group) {
        float min = x[offset], max = x[offset];
        float sumWeights = weights[0];
        float sumX = sumWeights * x[offset];
        for (int i = 1; i < 32; i++) {
            float value = x[offset + i];
            min = Math.min(min, value);
            max = Math.max(max, value);
            sumWeights += weights[i];
            sumX += weights[i] * value;
        }
        if (min > 0.0f) min = 0.0f;
        if (max == min) {
            for (int i = 0; i < 32; i++) levels[levelOffset + i] = 0;
            minima[group] = -min;
            return 0.0f;
        }
        float inverseScale = 31.0f / (max - min);
        float scale = 1.0f / inverseScale;
        float bestError = 0.0f;
        for (int i = 0; i < 32; i++) {
            int level = clamp(nearest(inverseScale * (x[offset + i] - min)), 0, 31);
            levels[levelOffset + i] = level;
            float difference = scale * level + min - x[offset + i];
            bestError += weights[i] * difference * difference;
        }
        for (int step = 0; step <= 15; step++) {
            inverseScale = (-0.5f + 0.1f * step + 31.0f) / (max - min);
            float sumL = 0.0f, sumL2 = 0.0f, sumXL = 0.0f;
            for (int i = 0; i < 32; i++) {
                int level = clamp(nearest(inverseScale * (x[offset + i] - min)), 0, 31);
                auxiliary[i] = level;
                sumL += weights[i] * level;
                sumL2 += weights[i] * level * level;
                sumXL += weights[i] * level * x[offset + i];
            }
            float determinant = sumWeights * sumL2 - sumL * sumL;
            if (determinant > 0.0f) {
                float candidateScale = (sumWeights * sumXL - sumX * sumL) / determinant;
                float candidateMin = (sumL2 * sumX - sumL * sumXL) / determinant;
                if (candidateMin > 0.0f) {
                    candidateMin = 0.0f;
                    candidateScale = sumXL / sumL2;
                }
                float error = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float difference = candidateScale * auxiliary[i] + candidateMin - x[offset + i];
                    error += weights[i] * difference * difference;
                }
                if (error < bestError) {
                    for (int i = 0; i < 32; i++) levels[levelOffset + i] = auxiliary[i];
                    bestError = error;
                    scale = candidateScale;
                    min = candidateMin;
                }
            }
        }
        minima[group] = -min;
        return scale;
    }

    private static byte[] packScales(int[] scales, int[] minima) {
        byte[] packed = new byte[12];
        for (int i = 0; i < 4; i++) {
            packed[i] = (byte) scales[i];
            packed[i + 4] = (byte) minima[i];
        }
        for (int i = 4; i < 8; i++) {
            packed[i + 4] = (byte) ((scales[i] & 15) | ((minima[i] & 15) << 4));
            packed[i - 4] |= (byte) ((scales[i] >>> 4) << 6);
            packed[i] |= (byte) ((minima[i] >>> 4) << 6);
        }
        return packed;
    }

    private static int nearest(float value) { return (int) Math.rint(value); }
    private static int clamp(int value, int min, int max) { return Math.max(min, Math.min(max, value)); }
}
