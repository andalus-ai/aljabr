package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Bounded-memory little-endian F32 to GGML F16 encoder. */
final class F32ToF16TensorTransformer implements GgufTensorPayloadTransformer {
    private static final int VALUES_PER_CHUNK = 16 * 1024;

    @Override
    public long outputLength(long sourceLength, long elements) throws IOException {
        try {
            if (sourceLength != Math.multiplyExact(elements, Float.BYTES)) {
                throw new IOException("F32 source length does not match tensor element count");
            }
            return Math.multiplyExact(elements, Short.BYTES);
        } catch (ArithmeticException overflow) {
            throw new IOException("F16 tensor payload size overflows", overflow);
        }
    }

    @Override
    public void transform(FileChannel source, long sourceOffset, long sourceLength,
                          FileChannel target) throws IOException {
        if (sourceLength % Float.BYTES != 0) {
            throw new IOException("F32 payload length must be divisible by four");
        }
        ByteBuffer input = ByteBuffer.allocate(VALUES_PER_CHUNK * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer output = ByteBuffer.allocate(VALUES_PER_CHUNK * Short.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        long remaining = sourceLength;
        long position = sourceOffset;
        while (remaining > 0) {
            int bytes = (int) Math.min(input.capacity(), remaining);
            bytes -= bytes % Float.BYTES;
            input.clear().limit(bytes);
            readFully(source, input, position);
            input.flip();
            output.clear();
            while (input.hasRemaining()) {
                output.putShort(Float.floatToFloat16(input.getFloat()));
            }
            output.flip();
            writeFully(target, output);
            position += bytes;
            remaining -= bytes;
        }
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
