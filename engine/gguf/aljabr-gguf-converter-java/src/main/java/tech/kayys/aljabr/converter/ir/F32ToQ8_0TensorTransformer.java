package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Bounded-memory encoder for the GGML Q8_0 32-value block layout. */
final class F32ToQ8_0TensorTransformer implements GgufTensorPayloadTransformer {
    private static final int BLOCK_VALUES = 32;
    private static final int SOURCE_BLOCK_BYTES = BLOCK_VALUES * Float.BYTES;
    private static final int TARGET_BLOCK_BYTES = Short.BYTES + BLOCK_VALUES;

    @Override
    public long outputLength(long sourceLength, long elements) throws IOException {
        try {
            if (elements % BLOCK_VALUES != 0 || sourceLength != Math.multiplyExact(elements, Float.BYTES)) {
                throw new IOException("Q8_0 requires F32 input with a multiple of 32 values");
            }
            return Math.multiplyExact(elements / BLOCK_VALUES, TARGET_BLOCK_BYTES);
        } catch (ArithmeticException overflow) {
            throw new IOException("Q8_0 tensor payload size overflows", overflow);
        }
    }

    @Override
    public void transform(FileChannel source, long sourceOffset, long sourceLength,
                          FileChannel target) throws IOException {
        if (sourceLength % SOURCE_BLOCK_BYTES != 0) {
            throw new IOException("Q8_0 source payload must contain complete 32-value F32 blocks");
        }
        ByteBuffer input = ByteBuffer.allocate(SOURCE_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer output = ByteBuffer.allocate(TARGET_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        long position = sourceOffset;
        long remaining = sourceLength;
        float[] values = new float[BLOCK_VALUES];
        while (remaining > 0) {
            input.clear();
            readFully(source, input, position);
            input.flip();
            float absoluteMaximum = 0.0f;
            for (int i = 0; i < BLOCK_VALUES; i++) {
                float value = input.getFloat();
                if (!Float.isFinite(value)) {
                    throw new IOException("Q8_0 cannot encode NaN or infinite tensor values");
                }
                values[i] = value;
                absoluteMaximum = Math.max(absoluteMaximum, Math.abs(value));
            }
            float scale = absoluteMaximum / 127.0f;
            short halfScale = Float.floatToFloat16(scale);
            float storedScale = Float.float16ToFloat(halfScale);
            if (!Float.isFinite(storedScale)) {
                throw new IOException("Q8_0 scale overflows the GGML F16 block scale");
            }
            if (scale != 0.0f && storedScale == 0.0f) {
                throw new IOException("Q8_0 scale underflows the GGML F16 block scale");
            }
            output.clear();
            output.putShort(halfScale);
            float inverseScale = scale == 0.0f ? 0.0f : 1.0f / scale;
            for (float value : values) {
                int quantized = scale == 0.0f ? 0 : roundAwayFromZero(value * inverseScale);
                output.put((byte) Math.max(-127, Math.min(127, quantized)));
            }
            output.flip();
            writeFully(target, output);
            position += SOURCE_BLOCK_BYTES;
            remaining -= SOURCE_BLOCK_BYTES;
        }
    }

    private static int roundAwayFromZero(float value) {
        return value >= 0.0f ? (int) Math.floor(value + 0.5f) : (int) Math.ceil(value - 0.5f);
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
