package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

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
        assertEquals(0.0f, Float.float16ToFloat(encoded.getShort()));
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
}
