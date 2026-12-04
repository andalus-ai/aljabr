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

/**
 * Byte-level checks against quantize_row_q6_K_ref at:
 * https://github.com/ggml-org/llama.cpp/blob/a274a3948fa5c917d54a3f28fe8af74bca513688/ggml/src/ggml-quants.c
 */
class F32ToQ6_KTensorTransformerTest {
    @TempDir
    Path temporaryDirectory;

    @Test
    void matchesGgmlReferenceForMultipleSuperBlocksAndSourceOffset() throws Exception {
        float[] values = new float[512];
        Random random = new Random(0x514b36L);
        for (int i = 0; i < values.length; i++) {
            values[i] = i < 16 ? 0.0f : (random.nextFloat() - 0.5f) * (i < 256 ? 29.0f : 0.003f);
        }
        Path source = temporaryDirectory.resolve("q6-k-source.bin");
        Path target = temporaryDirectory.resolve("q6-k-target.bin");
        ByteBuffer bytes = ByteBuffer.allocate(Long.BYTES + values.length * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        bytes.putLong(0x1020304050607080L);
        for (float value : values) bytes.putFloat(value);
        Files.write(source, bytes.array());

        F32ToQ6_KTensorTransformer transformer = new F32ToQ6_KTensorTransformer();
        assertEquals(420L, transformer.outputLength(values.length * Float.BYTES, values.length));
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            transformer.transform(input, Long.BYTES, values.length * Float.BYTES, output);
        }
        assertArrayEquals(ggmlReference(values), Files.readAllBytes(target));
    }

    @Test
    void emitsAnAllZeroBlockForZeroInput() throws Exception {
        Path source = temporaryDirectory.resolve("q6-k-zero-source.bin");
        Path target = temporaryDirectory.resolve("q6-k-zero-target.bin");
        Files.write(source, new byte[256 * Float.BYTES]);
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ6_KTensorTransformer().transform(input, 0, 256L * Float.BYTES, output);
        }
        assertArrayEquals(new byte[210], Files.readAllBytes(target));
    }

    @Test
    void rejectsNonFiniteValuesAndIncompleteSuperBlocks() throws Exception {
        Path source = temporaryDirectory.resolve("q6-k-invalid-source.bin");
        Path target = temporaryDirectory.resolve("q6-k-invalid-target.bin");
        ByteBuffer values = ByteBuffer.allocate(256 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        values.putFloat(Float.POSITIVE_INFINITY);
        for (int i = 1; i < 256; i++) values.putFloat(0.0f);
        Files.write(source, values.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ6_KTensorTransformer().transform(input, 0, values.capacity(), output));
        }
        assertThrows(IOException.class,
                () -> new F32ToQ6_KTensorTransformer().outputLength(255L * Float.BYTES, 255L));
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ6_KTensorTransformer().transform(
                            input, 0, 255L * Float.BYTES, output));
        }
    }

    private static byte[] ggmlReference(float[] values) {
        if (values.length % 256 != 0) throw new IllegalArgumentException("Q6_K reference requires full blocks");
        ByteBuffer output = ByteBuffer.allocate(values.length / 256 * 210).order(ByteOrder.LITTLE_ENDIAN);
        for (int block = 0; block < values.length / 256; block++) {
            float[] source = new float[256];
            System.arraycopy(values, block * 256, source, 0, 256);
            int[] levels = new int[256];
            float[] groupScales = new float[16];
            float maxAbsScale = 0.0f;
            float maxScale = 0.0f;
            for (int group = 0; group < 16; group++) {
                float scale = makeQxQuants(source, group * 16, levels, group * 16);
                groupScales[group] = scale;
                if (Math.abs(scale) > maxAbsScale) {
                    maxAbsScale = Math.abs(scale);
                    maxScale = scale;
                }
            }
            if (maxAbsScale < 1.0e-15f) {
                for (int i = 0; i < 210; i++) output.put((byte) 0);
                continue;
            }
            float inverseScale = -128.0f / maxScale;
            short halfScale = Float.floatToFloat16(1.0f / inverseScale);
            float storedScale = Float.float16ToFloat(halfScale);
            byte[] scales = new byte[16];
            for (int group = 0; group < 16; group++) {
                scales[group] = (byte) Math.min(127, nearestInt(inverseScale * groupScales[group]));
            }
            for (int group = 0; group < 16; group++) {
                float scale = storedScale * scales[group];
                if (scale == 0.0f) {
                    // GGML leaves zero-group levels as initialized by make_qx_quants.
                    continue;
                }
                for (int i = 0; i < 16; i++) {
                    int quantized = nearestInt(source[group * 16 + i] / scale);
                    levels[group * 16 + i] = Math.max(-32, Math.min(31, quantized)) + 32;
                }
            }

            byte[] ql = new byte[128];
            byte[] qh = new byte[64];
            for (int offset = 0; offset < 256; offset += 128) {
                int lowOffset = offset / 2;
                int highOffset = offset / 4;
                for (int i = 0; i < 32; i++) {
                    int q1 = levels[offset + i];
                    int q2 = levels[offset + i + 32];
                    int q3 = levels[offset + i + 64];
                    int q4 = levels[offset + i + 96];
                    ql[lowOffset + i] = (byte) ((q1 & 0x0f) | ((q3 & 0x0f) << 4));
                    ql[lowOffset + 32 + i] = (byte) ((q2 & 0x0f) | ((q4 & 0x0f) << 4));
                    qh[highOffset + i] = (byte) (((q1 >>> 4) & 3) | (((q2 >>> 4) & 3) << 2)
                            | (((q3 >>> 4) & 3) << 4) | (((q4 >>> 4) & 3) << 6));
                }
            }
            output.put(ql);
            output.put(qh);
            output.put(scales);
            output.putShort(halfScale);
        }
        return output.array();
    }

    private static float makeQxQuants(float[] values, int offset, int[] levels, int levelOffset) {
        float signedMaximum = 0.0f;
        float absoluteMaximum = 0.0f;
        for (int i = 0; i < 16; i++) {
            float value = values[offset + i];
            if (Math.abs(value) > absoluteMaximum) {
                absoluteMaximum = Math.abs(value);
                signedMaximum = value;
            }
        }
        if (absoluteMaximum < 1.0e-15f) {
            for (int i = 0; i < 16; i++) levels[levelOffset + i] = 0;
            return 0.0f;
        }
        float inverseScale = -32.0f / signedMaximum;
        float sumLx = 0.0f;
        float sumL2 = 0.0f;
        for (int i = 0; i < 16; i++) {
            float value = values[offset + i];
            int level = Math.max(-32, Math.min(31, nearestInt(inverseScale * value)));
            levels[levelOffset + i] = level + 32;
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
                float value = values[offset + i];
                int level = Math.max(-32, Math.min(31, nearestInt(inverseScale * value)));
                float weight = value * value;
                sumLx += weight * value * level;
                sumL2 += weight * level * level;
            }
            if (sumL2 > 0.0f && sumLx * sumLx > best * sumL2) {
                for (int i = 0; i < 16; i++) {
                    int level = Math.max(-32, Math.min(31, nearestInt(
                            inverseScale * values[offset + i])));
                    levels[levelOffset + i] = level + 32;
                }
                scale = sumLx / sumL2;
                best = scale * sumLx;
            }
        }
        return scale;
    }

    private static int nearestInt(float value) {
        return (int) Math.rint(value);
    }
}
