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
import java.security.MessageDigest;
import java.util.HexFormat;

import static org.junit.jupiter.api.Assertions.*;

class F32ToQ3_KTensorTransformerTest {
    @TempDir
    Path temporaryDirectory;

    @Test
    void emitsExactZeroAndConstantReferenceBlocks() throws Exception {
        assertMatches(new float[256], new byte[110], "zero");

        float[] positive = new float[256];
        java.util.Arrays.fill(positive, 1.0f);
        byte[] positiveExpected = new byte[110];
        positiveExpected[108] = 0x00;
        positiveExpected[109] = 0x20; // F16(1/128)
        assertMatches(positive, positiveExpected, "positive-constant");

        float[] negative = new float[256];
        java.util.Arrays.fill(negative, -1.0f);
        byte[] negativeExpected = new byte[110];
        negativeExpected[108] = 0x00;
        negativeExpected[109] = (byte) 0xa0; // F16(-1/128)
        assertMatches(negative, negativeExpected, "negative-constant");
    }

    @Test
    void matchesPinnedGgmlQ3KReferenceFixture() throws Exception {
        float[] values = new float[256];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) (Math.sin(i * 0.17) * 3.0);
        }
        Path source = temporaryDirectory.resolve("ggml-reference-source.bin");
        Path target = temporaryDirectory.resolve("ggml-reference-target.bin");
        ByteBuffer input = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) input.putFloat(value);
        Files.write(source, input.array());

        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ3_KTensorTransformer().transform(in, 0, input.capacity(), out);
        }

        String digest = HexFormat.of().formatHex(
                MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(target)));
        assertEquals("ea1fd57d8d76043b01c473f58a167096e9fa704401239b229aa4545270d9610d", digest,
                "Q3_K output must match the pinned GGML reference fixture");
    }

    @Test
    void writesMultipleBlocksAndHonorsSourceOffset() throws Exception {
        float[] values = new float[512];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) (Math.sin(i * 0.17) * (i < 256 ? 3.0 : 0.25));
        }
        Path source = temporaryDirectory.resolve("multi-source.bin");
        Path target = temporaryDirectory.resolve("multi-target.bin");
        ByteBuffer input = ByteBuffer.allocate(13 + values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 13; i++) input.put((byte) (i * 11));
        for (float value : values) input.putFloat(value);
        Files.write(source, input.array());

        F32ToQ3_KTensorTransformer transformer = new F32ToQ3_KTensorTransformer();
        assertEquals(220L, transformer.outputLength(values.length * Float.BYTES, values.length));
        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            transformer.transform(in, 13, values.length * Float.BYTES, out);
        }
        assertEquals(220L, Files.size(target));
    }

    @Test
    void rejectsNonFiniteValuesAndIncompleteBlocks() throws Exception {
        Path source = temporaryDirectory.resolve("invalid-source.bin");
        Path target = temporaryDirectory.resolve("invalid-target.bin");
        ByteBuffer input = ByteBuffer.allocate(256 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        input.putFloat(Float.NaN);
        for (int i = 1; i < 256; i++) input.putFloat(0.0f);
        Files.write(source, input.array());

        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ3_KTensorTransformer().transform(in, 0, input.capacity(), out));
        }
        assertThrows(IOException.class,
                () -> new F32ToQ3_KTensorTransformer().outputLength(255L * Float.BYTES, 255L));
        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ3_KTensorTransformer().transform(in, 0, 255L * Float.BYTES, out));
        }
    }

    private void assertMatches(float[] values, byte[] expected, String name) throws Exception {
        Path source = temporaryDirectory.resolve(name + "-source.bin");
        Path target = temporaryDirectory.resolve(name + "-target.bin");
        ByteBuffer input = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) input.putFloat(value);
        Files.write(source, input.array());

        F32ToQ3_KTensorTransformer transformer = new F32ToQ3_KTensorTransformer();
        assertEquals(110L, transformer.outputLength(input.capacity(), values.length));
        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            transformer.transform(in, 0, input.capacity(), out);
        }
        assertArrayEquals(expected, Files.readAllBytes(target), name);
    }
}
