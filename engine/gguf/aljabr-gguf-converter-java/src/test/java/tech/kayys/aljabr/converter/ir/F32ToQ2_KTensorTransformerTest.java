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

class F32ToQ2_KTensorTransformerTest {
    @TempDir
    Path temporaryDirectory;

    @Test
    void emitsExactZeroBlock() throws Exception {
        assertMatches(new float[256], new byte[84], "zero");
    }

    @Test
    void matchesPinnedGgmlQ2KReferenceDerivedFixture() throws Exception {
        float[] values = new float[256];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) (Math.sin(i * 0.17) * (i < 128 ? 3.0 : -0.7));
        }
        Path source = temporaryDirectory.resolve("ggml-reference-source.bin");
        Path target = temporaryDirectory.resolve("ggml-reference-target.bin");
        ByteBuffer input = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) input.putFloat(value);
        Files.write(source, input.array());

        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            new F32ToQ2_KTensorTransformer().transform(in, 0, input.capacity(), out);
        }

        String digest = HexFormat.of().formatHex(
                MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(target)));
        assertEquals("6c24adfdd50c64044eece0568d16fe1f82474fed87114f2829041648a818a9db", digest,
                "Q2_K output must match the pinned GGML reference-derived fixture");
    }

    @Test
    void writesMultipleBlocksAndHonorsSourceOffset() throws Exception {
        float[] values = new float[512];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) (Math.cos(i * 0.11) * (i < 256 ? 2.0 : 0.3));
        }
        Path source = temporaryDirectory.resolve("multi-source.bin");
        Path target = temporaryDirectory.resolve("multi-target.bin");
        ByteBuffer input = ByteBuffer.allocate(9 + values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 9; i++) input.put((byte) (i * 7));
        for (float value : values) input.putFloat(value);
        Files.write(source, input.array());

        F32ToQ2_KTensorTransformer transformer = new F32ToQ2_KTensorTransformer();
        assertEquals(168L, transformer.outputLength(values.length * Float.BYTES, values.length));
        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            transformer.transform(in, 9, values.length * Float.BYTES, out);
        }
        assertEquals(168L, Files.size(target));
    }

    @Test
    void rejectsNonFiniteValuesAndIncompleteBlocks() throws Exception {
        Path source = temporaryDirectory.resolve("invalid-source.bin");
        Path target = temporaryDirectory.resolve("invalid-target.bin");
        ByteBuffer input = ByteBuffer.allocate(256 * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        input.putFloat(Float.POSITIVE_INFINITY);
        for (int i = 1; i < 256; i++) input.putFloat(0.0f);
        Files.write(source, input.array());

        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ2_KTensorTransformer().transform(in, 0, input.capacity(), out));
        }
        assertThrows(IOException.class,
                () -> new F32ToQ2_KTensorTransformer().outputLength(255L * Float.BYTES, 255L));
        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.WRITE)) {
            assertThrows(IOException.class,
                    () -> new F32ToQ2_KTensorTransformer().transform(in, 0, 255L * Float.BYTES, out));
        }
    }

    private void assertMatches(float[] values, byte[] expected, String name) throws Exception {
        Path source = temporaryDirectory.resolve(name + "-source.bin");
        Path target = temporaryDirectory.resolve(name + "-target.bin");
        ByteBuffer input = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) input.putFloat(value);
        Files.write(source, input.array());

        F32ToQ2_KTensorTransformer transformer = new F32ToQ2_KTensorTransformer();
        assertEquals(84L, transformer.outputLength(input.capacity(), values.length));
        try (FileChannel in = FileChannel.open(source, StandardOpenOption.READ);
             FileChannel out = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            transformer.transform(in, 0, input.capacity(), out);
        }
        assertArrayEquals(expected, Files.readAllBytes(target), name);
    }
}
