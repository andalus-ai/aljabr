package tech.kayys.aljabr.converter.ir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;

/** Bounded-memory encoder for the GGML Q4_0 32-value block layout. */
final class F32ToQ4_0TensorTransformer implements GgufTensorPayloadTransformer {
    private static final int BLOCK_VALUES = 32;
    private static final int SOURCE_BLOCK_BYTES = BLOCK_VALUES * Float.BYTES;
    private static final int TARGET_BLOCK_BYTES = Short.BYTES + BLOCK_VALUES / 2;

    @Override
    public long outputLength(long sourceLength, long elements) throws IOException {
        try {
            if (elements % BLOCK_VALUES != 0 || sourceLength != Math.multiplyExact(elements, Float.BYTES)) {
                throw new IOException("Q4_0 requires F32 input with a multiple of 32 values");
            }
            return Math.multiplyExact(elements / BLOCK_VALUES, TARGET_BLOCK_BYTES);
        } catch (ArithmeticException overflow) {
            throw new IOException("Q4_0 tensor payload size overflows", overflow);
        }
    }

    @Override
    public void transform(FileChannel source, long sourceOffset, long sourceLength,
                          FileChannel target) throws IOException {
        if (sourceLength % SOURCE_BLOCK_BYTES != 0) {
            throw new IOException("Q4_0 source payload must contain complete 32-value F32 blocks");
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
            float absoluteMaximum = 0.0f;
            float signedMaximum = 0.0f;
            for (int i = 0; i < BLOCK_VALUES; i++) {
                float value = input.getFloat();
                if (!Float.isFinite(value)) {
                    throw new IOException("Q4_0 cannot encode NaN or infinite tensor values");
                }
                values[i] = value;
                float absoluteValue = Math.abs(value);
                if (absoluteMaximum < absoluteValue) {
                    absoluteMaximum = absoluteValue;
                    signedMaximum = value;
                }
            }

            // Match ggml quantize_row_q4_0_ref: the signed extremum determines
            // a negative or positive scale, and the packed values use +8.5f.
            float scale = signedMaximum / -8.0f;
            short halfScale = Float.floatToFloat16(scale);
            float storedScale = Float.float16ToFloat(halfScale);
            if (!Float.isFinite(storedScale)) {
                throw new IOException("Q4_0 scale overflows the GGML F16 block scale");
            }
            if (scale != 0.0f && storedScale == 0.0f) {
                throw new IOException("Q4_0 scale underflows the GGML F16 block scale");
            }
            float inverseScale = scale == 0.0f ? 0.0f : 1.0f / scale;
            output.clear();
            output.putShort(halfScale);
            for (int i = 0; i < BLOCK_VALUES / 2; i++) {
                int low = quantize(values[i], inverseScale);
                int high = quantize(values[i + BLOCK_VALUES / 2], inverseScale);
                output.put((byte) (low | (high << 4)));
            }
            output.flip();
            writeFully(target, output);
            position += SOURCE_BLOCK_BYTES;
            remaining -= SOURCE_BLOCK_BYTES;
        }
    }

    private static int quantize(float value, float inverseScale) {
        int quantized = (int) (value * inverseScale + 8.5f);
        return Math.min(15, quantized);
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
