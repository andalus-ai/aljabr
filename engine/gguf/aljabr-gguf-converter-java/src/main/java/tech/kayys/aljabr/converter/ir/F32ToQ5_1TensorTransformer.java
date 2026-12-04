package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Bounded-memory affine encoder for the GGML Q5_1 32-value block layout. */
final class F32ToQ5_1TensorTransformer implements GgufTensorPayloadTransformer {
    private static final int BLOCK_VALUES = 32;
    private static final int SOURCE_BLOCK_BYTES = BLOCK_VALUES * Float.BYTES;
    private static final int TARGET_BLOCK_BYTES = 2 * Short.BYTES + Integer.BYTES + BLOCK_VALUES / 2;

    @Override
    public long outputLength(long sourceLength, long elements) throws IOException {
        try {
            if (elements % BLOCK_VALUES != 0
                    || sourceLength != Math.multiplyExact(elements, Float.BYTES)) {
                throw new IOException("Q5_1 requires F32 input with a multiple of 32 values");
            }
            return Math.multiplyExact(elements / BLOCK_VALUES, TARGET_BLOCK_BYTES);
        } catch (ArithmeticException overflow) {
            throw new IOException("Q5_1 tensor payload size overflows", overflow);
        }
    }

    @Override
    public void transform(FileChannel source, long sourceOffset, long sourceLength,
                          FileChannel target) throws IOException {
        if (sourceLength % SOURCE_BLOCK_BYTES != 0) {
            throw new IOException("Q5_1 source payload must contain complete 32-value F32 blocks");
        }
        ByteBuffer input = ByteBuffer.allocate(SOURCE_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer output = ByteBuffer.allocate(TARGET_BLOCK_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        float[] values = new float[BLOCK_VALUES];
        long position = sourceOffset;
        long remaining = sourceLength;
        while (remaining > 0) {
            input.clear();
            readFully(source, input, position);
            input.flip();
            float minimum = Float.POSITIVE_INFINITY;
            float maximum = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < BLOCK_VALUES; i++) {
                float value = input.getFloat();
                if (!Float.isFinite(value)) {
                    throw new IOException("Q5_1 cannot encode NaN or infinite tensor values");
                }
                values[i] = value;
                minimum = Math.min(minimum, value);
                maximum = Math.max(maximum, value);
            }

            // Match ggml quantize_row_q5_1_ref. Quantization uses the original
            // F32 min and scale; the serialized header stores both as F16.
            float scale = (maximum - minimum) / 31.0f;
            float inverseScale = scale == 0.0f ? 0.0f : 1.0f / scale;
            short halfScale = Float.floatToFloat16(scale);
            short halfMinimum = Float.floatToFloat16(minimum);
            float storedScale = Float.float16ToFloat(halfScale);
            float storedMinimum = Float.float16ToFloat(halfMinimum);
            if (!Float.isFinite(storedScale) || !Float.isFinite(storedMinimum)) {
                throw new IOException("Q5_1 scale or minimum overflows the GGML F16 block header");
            }
            if ((scale != 0.0f && storedScale == 0.0f)
                    || (minimum != 0.0f && storedMinimum == 0.0f)) {
                throw new IOException("Q5_1 scale or minimum underflows the GGML F16 block header");
            }

            int highBits = 0;
            byte[] packedValues = new byte[BLOCK_VALUES / 2];
            for (int i = 0; i < BLOCK_VALUES / 2; i++) {
                int low = quantize(values[i], minimum, inverseScale);
                int high = quantize(values[i + BLOCK_VALUES / 2], minimum, inverseScale);
                packedValues[i] = (byte) ((low & 0x0F) | ((high & 0x0F) << 4));
                highBits |= ((low >>> 4) & 1) << i;
                highBits |= ((high >>> 4) & 1) << (i + BLOCK_VALUES / 2);
            }

            output.clear();
            output.putShort(halfScale);
            output.putShort(halfMinimum);
            output.putInt(highBits);
            output.put(packedValues);
            output.flip();
            writeFully(target, output);
            position += SOURCE_BLOCK_BYTES;
            remaining -= SOURCE_BLOCK_BYTES;
        }
    }

    private static int quantize(float value, float minimum, float inverseScale) {
        return (int) ((value - minimum) * inverseScale + 0.5f);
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
