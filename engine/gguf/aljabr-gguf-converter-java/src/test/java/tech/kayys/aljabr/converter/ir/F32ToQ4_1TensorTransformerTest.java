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

class F32ToQ4_1TensorTransformerTest {
    @TempDir
    Path temporaryDirectory;

    /**
     * Byte-level cross-check against quantize_row_q4_1_ref at the pinned
     * llama.cpp revision:
     * https://github.com/ggml-org/llama.cpp/blob/a274a3948fa5c917d54a3f28fe8af74bca513688/ggml/src/ggml-quants.c
     */
    @Test
    void matchesGgmlReferenceForMultipleBlocksAndNonzeroSourceOffset() throws Exception {
        Path source = temporaryDirectory.resolve("q4-1-source.bin");
        Path target = temporaryDirectory.resolve("q4-1-target.bin");
        Random random = new Random(0x514431L);
        float[] values = new float[64];
        ByteBuffer sourceBytes = ByteBuffer.allocate(Long.BYTES + values.length * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        sourceBytes.putLong(0x1122334455667788L);
        for (int i = 0; i < values.length; i++) {
            values[i] = (random.nextFloat() - 0.5f) * (i < 32 ? 37.0f : 0.017f);
            sourceBytes.putFloat(values[i]);
        }
        Files.write(source, sourceBytes.array());

        var transformer = new F32ToQ4_1TensorTransformer();
        assertEquals(40L, transformer.outputLength(values.length * Float.BYTES, values.length));
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            transformer.transform(input, Long.BYTES, values.length * Float.BYTES, output);
        }

        assertArrayEquals(ggmlQ4_1Reference(values), Files.readAllBytes(target));
    }

    @Test
    void encodesConstantBlockWithZeroScaleAndStoredMinimum() throws Exception {
        Path source = temporaryDirectory.resolve("q4-1-constant-source.bin");
        Path target = temporaryDirectory.resolve("q4-1-constant-target.bin");
        ByteBuffer values = ByteBuffer.allocate(32 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 32; i++) values.putFloat(-2.5f);
        Files.write(source, values.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ4_1TensorTransformer().transform(input, 0, values.capacity(), output);
        }

        ByteBuffer encoded = ByteBuffer.wrap(Files.readAllBytes(target)).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(0.0f, Float.float16ToFloat(encoded.getShort()));
        assertEquals(-2.5f, Float.float16ToFloat(encoded.getShort()));
        while (encoded.hasRemaining()) assertEquals((byte) 0, encoded.get());
    }

    @Test
    void rejectsNonFiniteValuesAndIncompleteBlocks() throws Exception {
        Path source = temporaryDirectory.resolve("q4-1-invalid-source.bin");
        Path target = temporaryDirectory.resolve("q4-1-invalid-target.bin");
        ByteBuffer values = ByteBuffer.allocate(32 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        values.putFloat(Float.NaN);
        for (int i = 1; i < 32; i++) values.putFloat(0.0f);
        Files.write(source, values.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ4_1TensorTransformer().transform(input, 0, values.capacity(), output));
        }
        assertThrows(IOException.class,
                () -> new F32ToQ4_1TensorTransformer().outputLength(31L * Float.BYTES, 31L));
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ4_1TensorTransformer().transform(
                            input, 0, 31L * Float.BYTES, output));
        }
    }

    private static byte[] ggmlQ4_1Reference(float[] values) {
        if (values.length % 32 != 0) {
            throw new IllegalArgumentException("reference input must use full blocks");
        }
        ByteBuffer encoded = ByteBuffer.allocate(values.length / 32 * 20).order(ByteOrder.LITTLE_ENDIAN);
        for (int block = 0; block < values.length / 32; block++) {
            float minimum = Float.MAX_VALUE;
            float maximum = -Float.MAX_VALUE;
            for (int i = 0; i < 32; i++) {
                float value = values[block * 32 + i];
                minimum = Math.min(minimum, value);
                maximum = Math.max(maximum, value);
            }
            float scale = (maximum - minimum) / 15.0f;
            float inverseScale = scale == 0.0f ? 0.0f : 1.0f / scale;
            encoded.putShort(Float.floatToFloat16(scale));
            encoded.putShort(Float.floatToFloat16(minimum));
            for (int i = 0; i < 16; i++) {
                int low = Math.min(15, (int) ((values[block * 32 + i] - minimum) * inverseScale + 0.5f));
                int high = Math.min(15,
                        (int) ((values[block * 32 + 16 + i] - minimum) * inverseScale + 0.5f));
                encoded.put((byte) (low | (high << 4)));
            }
        }
        return encoded.array();
    }
}
