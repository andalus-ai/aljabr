package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

class GgufTensorPayloadTransformerTest {
    @TempDir Path temporaryDirectory;

    @Test
    void encodesF32ToF16InLittleEndianOrder() throws Exception {
        Path source = temporaryDirectory.resolve("f32.bin");
        Path target = temporaryDirectory.resolve("f16.bin");
        byte[] values = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
                .putFloat(1.5f).putFloat(-2.0f).putFloat(0.3333f).array();
        Files.write(source, values);
        var encoder = new F32ToF16TensorTransformer();

        assertEquals(6L, encoder.outputLength(values.length, 3));
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            encoder.transform(input, 0, values.length, output);
        }

        ByteBuffer encoded = ByteBuffer.wrap(Files.readAllBytes(target)).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(Float.floatToFloat16(1.5f), encoded.getShort());
        assertEquals(Float.floatToFloat16(-2.0f), encoded.getShort());
        assertEquals(Float.floatToFloat16(0.3333f), encoded.getShort());
    }

    @Test
    void encodesQ8ZeroBlocksUsingFp16ScaleAndSignedBytes() throws Exception {
        Path source = temporaryDirectory.resolve("q8-source.bin");
        Path target = temporaryDirectory.resolve("q8-target.bin");
        ByteBuffer values = ByteBuffer.allocate(32 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        values.putFloat(127.0f).putFloat(-127.0f).putFloat(1.5f).putFloat(-1.5f);
        for (int i = 4; i < 32; i++) values.putFloat(0.0f);
        Files.write(source, values.array());
        var encoder = new F32ToQ8_0TensorTransformer();

        assertEquals(34L, encoder.outputLength(values.capacity(), 32));
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            encoder.transform(input, 0, values.capacity(), output);
        }

        ByteBuffer encoded = ByteBuffer.wrap(Files.readAllBytes(target)).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(1.0f, Float.float16ToFloat(encoded.getShort()));
        assertEquals(127, encoded.get());
        assertEquals(-127, encoded.get());
        assertEquals(2, encoded.get());
        assertEquals(-2, encoded.get());
        while (encoded.hasRemaining()) assertEquals(0, encoded.get());
    }

    /**
     * Cross-checks the byte representation against llama.cpp's deterministic
     * quantize_row_q8_0_ref implementation:
     * https://github.com/ggml-org/llama.cpp/blob/a274a3948fa5c917d54a3f28fe8af74bca513688/ggml/src/ggml-quants.c
     */
    @Test
    void matchesGgmlQ8ZeroReferenceForMultipleNonTrivialBlocksAndSourceOffset() throws Exception {
        Path source = temporaryDirectory.resolve("q8-reference-source.bin");
        Path target = temporaryDirectory.resolve("q8-reference-target.bin");
        Random random = new Random(0x514830L);
        float[] values = new float[64];
        ByteBuffer sourceBytes = ByteBuffer.allocate(8 + values.length * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        sourceBytes.putLong(0x1122334455667788L);
        for (int i = 0; i < values.length; i++) {
            values[i] = (random.nextFloat() - 0.5f) * (i < 32 ? 19.75f : 0.0137f);
            sourceBytes.putFloat(values[i]);
        }
        Files.write(source, sourceBytes.array());

        byte[] expected = ggmlQ8ZeroReference(values);
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ8_0TensorTransformer().transform(
                    input, Long.BYTES, values.length * Float.BYTES, output);
        }

        assertArrayEquals(expected, Files.readAllBytes(target));
    }

    @Test
    void rejectsQ8ZeroPayloadsThatDoNotContainCompleteBlocks() {
        assertThrows(java.io.IOException.class,
                () -> new F32ToQ8_0TensorTransformer().outputLength(31L * Float.BYTES, 31L));
    }

    private static byte[] ggmlQ8ZeroReference(float[] values) {
        if (values.length % 32 != 0) throw new IllegalArgumentException("reference input must use full blocks");
        ByteBuffer encoded = ByteBuffer.allocate(values.length / 32 * 34).order(ByteOrder.LITTLE_ENDIAN);
        for (int block = 0; block < values.length / 32; block++) {
            float absoluteMaximum = 0.0f;
            for (int i = 0; i < 32; i++) {
                absoluteMaximum = Math.max(absoluteMaximum, Math.abs(values[block * 32 + i]));
            }
            float scale = absoluteMaximum / 127.0f;
            float inverseScale = scale == 0.0f ? 0.0f : 1.0f / scale;
            encoded.putShort(Float.floatToFloat16(scale));
            for (int i = 0; i < 32; i++) {
                float normalized = values[block * 32 + i] * inverseScale;
                int rounded = normalized >= 0.0f
                        ? (int) Math.floor(normalized + 0.5f)
                        : (int) Math.ceil(normalized - 0.5f);
                encoded.put((byte) rounded);
            }
        }
        return encoded.array();
    }

    /**
     * Cross-checks the packed nibble order and signed scale against llama.cpp's
     * quantize_row_q4_0_ref implementation at the pinned reference revision:
     * https://github.com/ggml-org/llama.cpp/blob/a274a3948fa5c917d54a3f28fe8af74bca513688/ggml/src/ggml-quants.c
     */
    @Test
    void matchesGgmlQ4ZeroReferenceForSignedExtremaAndPackedNibbles() throws Exception {
        Path source = temporaryDirectory.resolve("q4-reference-source.bin");
        Path target = temporaryDirectory.resolve("q4-reference-target.bin");
        float[] values = new float[32];
        values[0] = -11.0f;
        values[1] = 11.0f;
        values[2] = -5.5f;
        values[3] = 5.5f;
        for (int i = 4; i < values.length; i++) {
            values[i] = (float) (Math.sin(i * 0.73) * 8.25);
        }
        ByteBuffer sourceBytes = ByteBuffer.allocate(values.length * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) sourceBytes.putFloat(value);
        Files.write(source, sourceBytes.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ4_0TensorTransformer().transform(
                    input, 0, sourceBytes.capacity(), output);
        }

        assertArrayEquals(ggmlQ4ZeroReference(values), Files.readAllBytes(target));
    }

    @Test
    void encodesAllZeroQ4BlockWithZeroScaleAndNeutralNibbles() throws Exception {
        Path source = temporaryDirectory.resolve("q4-zero-source.bin");
        Path target = temporaryDirectory.resolve("q4-zero-target.bin");
        Files.write(source, new byte[32 * Float.BYTES]);

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ4_0TensorTransformer().transform(input, 0, Files.size(source), output);
        }

        ByteBuffer encoded = ByteBuffer.wrap(Files.readAllBytes(target)).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(0.0f, Float.float16ToFloat(encoded.getShort()), 0.0f);
        while (encoded.hasRemaining()) assertEquals((byte) 0x88, encoded.get());
    }

    @Test
    void rejectsQ4ZeroPayloadsThatDoNotContainCompleteBlocks() {
        assertThrows(java.io.IOException.class,
                () -> new F32ToQ4_0TensorTransformer().outputLength(31L * Float.BYTES, 31L));
    }

    private static byte[] ggmlQ4ZeroReference(float[] values) {
        if (values.length % 32 != 0) throw new IllegalArgumentException("reference input must use full blocks");
        ByteBuffer encoded = ByteBuffer.allocate(values.length / 32 * 18).order(ByteOrder.LITTLE_ENDIAN);
        for (int block = 0; block < values.length / 32; block++) {
            float absoluteMaximum = 0.0f;
            float signedMaximum = 0.0f;
            for (int i = 0; i < 32; i++) {
                float value = values[block * 32 + i];
                if (absoluteMaximum < Math.abs(value)) {
                    absoluteMaximum = Math.abs(value);
                    signedMaximum = value;
                }
            }
            float scale = signedMaximum / -8.0f;
            float inverseScale = scale == 0.0f ? 0.0f : 1.0f / scale;
            encoded.putShort(Float.floatToFloat16(scale));
            for (int i = 0; i < 16; i++) {
                int low = Math.min(15, (int) (values[block * 32 + i] * inverseScale + 8.5f));
                int high = Math.min(15, (int) (values[block * 32 + 16 + i] * inverseScale + 8.5f));
                encoded.put((byte) (low | (high << 4)));
            }
        }
        return encoded.array();
    }

    @Test
    void rejectsNonFiniteQ4Values() throws Exception {
        Path source = temporaryDirectory.resolve("q4-non-finite.bin");
        Path target = temporaryDirectory.resolve("q4-non-finite-output.bin");
        ByteBuffer values = ByteBuffer.allocate(32 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        values.putFloat(Float.POSITIVE_INFINITY);
        for (int i = 1; i < 32; i++) values.putFloat(0.0f);
        Files.write(source, values.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            assertThrows(java.io.IOException.class,
                    () -> new F32ToQ4_0TensorTransformer().transform(input, 0, values.capacity(), output));
        }
    }

    @Test
    void encodesAllZeroQ8BlockWithoutNanScale() throws Exception {
        Path source = temporaryDirectory.resolve("zero-source.bin");
        Path target = temporaryDirectory.resolve("zero-target.bin");
        Files.write(source, new byte[32 * Float.BYTES]);
        var encoder = new F32ToQ8_0TensorTransformer();

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            encoder.transform(input, 0, Files.size(source), output);
        }

        ByteBuffer encoded = ByteBuffer.wrap(Files.readAllBytes(target)).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(0.0f, Float.float16ToFloat(encoded.getShort()), 0.0f);
        while (encoded.hasRemaining()) assertEquals(0, encoded.get());
    }

    @Test
    void rejectsNonFiniteQ8Values() throws Exception {
        Path source = temporaryDirectory.resolve("non-finite.bin");
        Path target = temporaryDirectory.resolve("non-finite-output.bin");
        ByteBuffer values = ByteBuffer.allocate(32 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        values.putFloat(Float.NaN);
        for (int i = 1; i < 32; i++) values.putFloat(0.0f);
        Files.write(source, values.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            assertThrows(java.io.IOException.class,
                    () -> new F32ToQ8_0TensorTransformer().transform(input, 0, values.capacity(), output));
        }
    }
    /**
     * Cross-checks Q5_0 scale, high-bit mask, and nibble order against
     * llama.cpp quantize_row_q5_0_ref at the pinned reference revision:
     * https://github.com/ggml-org/llama.cpp/blob/a274a3948fa5c917d54a3f28fe8af74bca513688/ggml/src/ggml-quants.c
     */
    @Test
    void matchesGgmlQ5ZeroReferenceForMultipleBlocksAndSourceOffset() throws Exception {
        Path source = temporaryDirectory.resolve("q5-reference-source.bin");
        Path target = temporaryDirectory.resolve("q5-reference-target.bin");
        Random random = new Random(0x514530L);
        float[] values = new float[64];
        ByteBuffer sourceBytes = ByteBuffer.allocate(8 + values.length * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        sourceBytes.putLong(0x7766554433221100L);
        for (int i = 0; i < values.length; i++) {
            values[i] = (random.nextFloat() - 0.5f) * (i < 32 ? 29.0f : 0.021f);
            sourceBytes.putFloat(values[i]);
        }
        Files.write(source, sourceBytes.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ5_0TensorTransformer().transform(
                    input, Long.BYTES, values.length * Float.BYTES, output);
        }

        assertArrayEquals(ggmlQ5ZeroReference(values), Files.readAllBytes(target));
    }

    @Test
    void encodesAllZeroQ5BlockWithZeroScaleAndFiveBitMidpoint() throws Exception {
        Path source = temporaryDirectory.resolve("q5-zero-source.bin");
        Path target = temporaryDirectory.resolve("q5-zero-target.bin");
        Files.write(source, new byte[32 * Float.BYTES]);

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ5_0TensorTransformer().transform(input, 0, Files.size(source), output);
        }

        ByteBuffer encoded = ByteBuffer.wrap(Files.readAllBytes(target)).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(0.0f, Float.float16ToFloat(encoded.getShort()), 0.0f);
        assertEquals(0xFFFF_FFFF, encoded.getInt());
        while (encoded.hasRemaining()) assertEquals((byte) 0, encoded.get());
    }

    @Test
    void rejectsQ5ZeroPayloadsThatDoNotContainCompleteBlocks() {
        assertThrows(java.io.IOException.class,
                () -> new F32ToQ5_0TensorTransformer().outputLength(31L * Float.BYTES, 31L));
    }

    @Test
    void rejectsNonFiniteQ5Values() throws Exception {
        Path source = temporaryDirectory.resolve("q5-non-finite.bin");
        Path target = temporaryDirectory.resolve("q5-non-finite-output.bin");
        ByteBuffer values = ByteBuffer.allocate(32 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        values.putFloat(Float.NaN);
        for (int i = 1; i < 32; i++) values.putFloat(0.0f);
        Files.write(source, values.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            assertThrows(java.io.IOException.class,
                    () -> new F32ToQ5_0TensorTransformer().transform(input, 0, values.capacity(), output));
        }
    }

    private static byte[] ggmlQ5ZeroReference(float[] values) {
        if (values.length % 32 != 0) throw new IllegalArgumentException("reference input must use full blocks");
        ByteBuffer encoded = ByteBuffer.allocate(values.length / 32 * 22).order(ByteOrder.LITTLE_ENDIAN);
        for (int block = 0; block < values.length / 32; block++) {
            float absoluteMaximum = 0.0f;
            float signedMaximum = 0.0f;
            for (int i = 0; i < 32; i++) {
                float value = values[block * 32 + i];
                if (absoluteMaximum < Math.abs(value)) {
                    absoluteMaximum = Math.abs(value);
                    signedMaximum = value;
                }
            }
            float scale = signedMaximum / -16.0f;
            float inverseScale = scale == 0.0f ? 0.0f : 1.0f / scale;
            encoded.putShort(Float.floatToFloat16(scale));
            int highBits = 0;
            byte[] packed = new byte[16];
            for (int i = 0; i < 16; i++) {
                int low = Math.min(31, (int) (values[block * 32 + i] * inverseScale + 16.5f));
                int high = Math.min(31, (int) (values[block * 32 + 16 + i] * inverseScale + 16.5f));
                packed[i] = (byte) ((low & 0x0F) | ((high & 0x0F) << 4));
                highBits |= ((low & 0x10) >>> 4) << i;
                highBits |= ((high & 0x10) >>> 4) << (i + 16);
            }
            encoded.putInt(highBits);
            encoded.put(packed);
        }
        return encoded.array();
    }

    /**
     * Cross-checks Q5_1 affine scale, minimum, high-bit mask, and nibble order
     * against llama.cpp quantize_row_q5_1_ref at the pinned reference revision:
     * https://github.com/ggml-org/llama.cpp/blob/a274a3948fa5c917d54a3f28fe8af74bca513688/ggml/src/ggml-quants.c
     */
    @Test
    void matchesGgmlQ5OneReferenceForMultipleBlocksAndSourceOffset() throws Exception {
        Path source = temporaryDirectory.resolve("q5-one-reference-source.bin");
        Path target = temporaryDirectory.resolve("q5-one-reference-target.bin");
        Random random = new Random(0x514531L);
        float[] values = new float[64];
        ByteBuffer sourceBytes = ByteBuffer.allocate(8 + values.length * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
        sourceBytes.putLong(0x7766554433221100L);
        for (int i = 0; i < values.length; i++) {
            values[i] = (random.nextFloat() - 0.5f) * (i < 32 ? 29.0f : 0.021f)
                    + (i < 32 ? -4.25f : 0.0031f);
            sourceBytes.putFloat(values[i]);
        }
        Files.write(source, sourceBytes.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ5_1TensorTransformer().transform(
                    input, Long.BYTES, values.length * Float.BYTES, output);
        }

        assertArrayEquals(ggmlQ5OneReference(values), Files.readAllBytes(target));
    }

    @Test
    void encodesConstantQ5OneBlockWithZeroScaleAndStoredMinimum() throws Exception {
        Path source = temporaryDirectory.resolve("q5-one-constant-source.bin");
        Path target = temporaryDirectory.resolve("q5-one-constant-target.bin");
        ByteBuffer values = ByteBuffer.allocate(32 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 32; i++) values.putFloat(-3.25f);
        Files.write(source, values.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ5_1TensorTransformer().transform(input, 0, values.capacity(), output);
        }

        ByteBuffer encoded = ByteBuffer.wrap(Files.readAllBytes(target)).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(0.0f, Float.float16ToFloat(encoded.getShort()), 0.0f);
        assertEquals(Float.float16ToFloat(Float.floatToFloat16(-3.25f)),
                Float.float16ToFloat(encoded.getShort()));
        assertEquals(0, encoded.getInt());
        while (encoded.hasRemaining()) assertEquals((byte) 0, encoded.get());
    }

    @Test
    void rejectsQ5OnePayloadsThatDoNotContainCompleteBlocks() {
        assertThrows(java.io.IOException.class,
                () -> new F32ToQ5_1TensorTransformer().outputLength(31L * Float.BYTES, 31L));
    }

    @Test
    void rejectsNonFiniteQ5OneValues() throws Exception {
        Path source = temporaryDirectory.resolve("q5-one-non-finite.bin");
        Path target = temporaryDirectory.resolve("q5-one-non-finite-output.bin");
        ByteBuffer values = ByteBuffer.allocate(32 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        values.putFloat(Float.POSITIVE_INFINITY);
        for (int i = 1; i < 32; i++) values.putFloat(0.0f);
        Files.write(source, values.array());

        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            assertThrows(java.io.IOException.class,
                    () -> new F32ToQ5_1TensorTransformer().transform(input, 0, values.capacity(), output));
        }
    }

    private static byte[] ggmlQ5OneReference(float[] values) {
        if (values.length % 32 != 0) throw new IllegalArgumentException("reference input must use full blocks");
        ByteBuffer encoded = ByteBuffer.allocate(values.length / 32 * 24).order(ByteOrder.LITTLE_ENDIAN);
        for (int block = 0; block < values.length / 32; block++) {
            float minimum = Float.POSITIVE_INFINITY;
            float maximum = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < 32; i++) {
                float value = values[block * 32 + i];
                minimum = Math.min(minimum, value);
                maximum = Math.max(maximum, value);
            }
            float scale = (maximum - minimum) / 31.0f;
            float inverseScale = scale == 0.0f ? 0.0f : 1.0f / scale;
            encoded.putShort(Float.floatToFloat16(scale));
            encoded.putShort(Float.floatToFloat16(minimum));
            int highBits = 0;
            byte[] packed = new byte[16];
            for (int i = 0; i < 16; i++) {
                int low = (int) ((values[block * 32 + i] - minimum) * inverseScale + 0.5f);
                int high = (int) ((values[block * 32 + 16 + i] - minimum) * inverseScale + 0.5f);
                packed[i] = (byte) ((low & 0x0F) | ((high & 0x0F) << 4));
                highBits |= ((low & 0x10) >>> 4) << i;
                highBits |= ((high & 0x10) >>> 4) << (i + 16);
            }
            encoded.putInt(highBits);
            encoded.put(packed);
        }
        return encoded.array();
    }

}
