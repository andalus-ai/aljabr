package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.spi.model.ir.PayloadReference;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.channels.WritableByteChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.Locale;

/**
 * Owns GGUF tensor payload validation, bounded-memory copying and verified
 * block decoders used by the Safetensors adapter.
 */
final class SafetensorsTensorPayloadWriter {
    private SafetensorsTensorPayloadWriter() { }

    private static final int COPY_BUFFER_BYTES = 1024 * 1024;
    private static final int BLOCKS_PER_BATCH = 1024;

    static TensorEncoding encoding(TensorDescriptor tensor) throws IOException {
        String dtype = tensor.dataType().toUpperCase(Locale.ROOT);
        return switch (dtype) {
            case "F8_E4M3", "F8_E5M2", "F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64" ->
                    TensorEncoding.raw(dtype, bytesPerElement(dtype));
            case "Q1_0" -> TensorEncoding.dequantized("Q1_0", 18, 128);
            case "MXFP4" -> TensorEncoding.dequantized("MXFP4", 17, 32);
            case "NVFP4" -> TensorEncoding.dequantized("NVFP4", 36, 64);
            case "TQ1_0" -> TensorEncoding.dequantized("TQ1_0", 54, 256);
            case "TQ2_0" -> TensorEncoding.dequantized("TQ2_0", 66, 256);
            case "IQ1_M" -> TensorEncoding.dequantized("IQ1_M", 56, 256);
            case "IQ1_S" -> TensorEncoding.dequantized("IQ1_S", 50, 256);
            case "IQ2_XXS" -> TensorEncoding.dequantized("IQ2_XXS", 66, 256);
            case "IQ2_XS" -> TensorEncoding.dequantized("IQ2_XS", 74, 256);
            case "IQ2_S" -> TensorEncoding.dequantized("IQ2_S", 82, 256);
            case "IQ3_S" -> TensorEncoding.dequantized("IQ3_S", 110, 256);
            case "IQ3_XXS" -> TensorEncoding.dequantized("IQ3_XXS", 98, 256);
            case "IQ4_NL" -> TensorEncoding.dequantized("IQ4_NL", 18, 32);
            case "IQ4_XS" -> TensorEncoding.dequantized("IQ4_XS", 136, 256);
            case "Q2_0" -> TensorEncoding.dequantized("Q2_0", 18, 64);
            case "Q2_K" -> TensorEncoding.dequantized("Q2_K", 84, 256);
            case "Q3_K" -> TensorEncoding.dequantized("Q3_K", 110, 256);
            case "Q4_K" -> TensorEncoding.dequantized("Q4_K", 144, 256);
            case "Q5_K" -> TensorEncoding.dequantized("Q5_K", 176, 256);
            case "Q4_0" -> TensorEncoding.dequantized("Q4_0", 18, 32);
            case "Q4_1" -> TensorEncoding.dequantized("Q4_1", 20, 32);
            case "Q5_0" -> TensorEncoding.dequantized("Q5_0", 22, 32);
            case "Q5_1" -> TensorEncoding.dequantized("Q5_1", 24, 32);
            case "Q8_0" -> TensorEncoding.dequantized("Q8_0", 34, 32);
            case "Q6_K" -> TensorEncoding.dequantized("Q6_K", 210, 256);
            default -> throw new IOException("No verified GGUF-to-Safetensors decoder for dtype '"
                    + tensor.dataType() + "' (tensor " + tensor.name() + ")");
        };
    }

    static boolean isDequantizedType(String dtype) {
        return switch (dtype.toUpperCase(Locale.ROOT)) {
            case "Q1_0", "MXFP4", "NVFP4", "TQ1_0", "TQ2_0", "IQ1_M", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "IQ4_NL", "IQ4_XS", "Q2_0", "Q2_K", "Q3_K", "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0" -> true;
            default -> false;
        };
    }

    private static int bytesPerElement(String dtype) {
        return switch (dtype) {
            case "I8", "F8_E4M3", "F8_E5M2" -> 1;
            case "F16", "BF16", "I16" -> 2;
            case "F32", "I32" -> 4;
            case "F64", "I64" -> 8;
            default -> throw new IllegalArgumentException("Unsupported scalar dtype " + dtype);
        };
    }

    static void validatePayload(
            TensorDescriptor tensor, PayloadReference payload, Path source, TensorEncoding encoding)
            throws IOException {
        long elements = 1L;
        try {
            if (tensor.shape().isEmpty() || tensor.shape().stream().anyMatch(d -> d == null || d <= 0L)) {
                throw new IOException("Tensor dimensions must be positive: " + tensor.name());
            }
            for (long dimension : tensor.shape()) {
                elements = Math.multiplyExact(elements, dimension);
            }
            if (encoding.dequantized() && elements % encoding.elementsPerBlock() != 0L) {
                throw new IOException("Tensor '" + tensor.name() + "' element count must be divisible by "
                        + encoding.elementsPerBlock() + " for " + encoding.ggmlType());
            }
            long expectedInput = encoding.inputBytes(elements);
            long expectedOutput = encoding.outputBytes(elements);
            if (payload.length() != expectedInput) {
                throw new IOException("Tensor '" + tensor.name() + "' declares " + payload.length()
                        + " input bytes but " + encoding.ggmlType() + " requires " + expectedInput);
            }
            long end = Math.addExact(payload.offset(), payload.length());
            if (!Files.isRegularFile(source) || end > Files.size(source)) {
                throw new IOException("Tensor '" + tensor.name() + "' payload range exceeds source file");
            }
            if (expectedOutput <= 0L) {
                throw new IOException("Tensor output size must be positive: " + tensor.name());
            }
        } catch (ArithmeticException overflow) {
            throw new IOException("Tensor shape or payload size overflows for " + tensor.name(), overflow);
        }
    }

    static void writePayload(
            PayloadReference payload, Path source, TensorDescriptor tensor,
            TensorEncoding encoding, WritableByteChannel output) throws IOException {
        try (FileChannel input = FileChannel.open(source, StandardOpenOption.READ)) {
            if (encoding.dequantized()) {
                dequantize(input, payload.offset(), tensor.shape(), encoding, output);
            } else {
                copy(input, payload.offset(), payload.length(), output);
            }
        }
    }

    private static void copy(FileChannel input, long offset, long length, WritableByteChannel output)
            throws IOException {
        ByteBuffer buffer = ByteBuffer.allocateDirect(COPY_BUFFER_BYTES);
        long position = offset;
        long remaining = length;
        while (remaining > 0L) {
            checkInterrupted();
            buffer.clear();
            buffer.limit((int) Math.min(buffer.capacity(), remaining));
            int read = input.read(buffer, position);
            if (read < 0) throw new IOException("Unexpected end of GGUF tensor payload");
            if (read == 0) continue;
            buffer.flip();
            writeFully(output, buffer);
            position += read;
            remaining -= read;
        }
    }

    private static void dequantize(
            FileChannel input, long offset, List<Long> shape, TensorEncoding encoding,
            WritableByteChannel output) throws IOException {
        String type = encoding.ggmlType();
        long elements = 1L;
        for (long dimension : shape) elements = Math.multiplyExact(elements, dimension);
        int blockBytes = encoding.scalarBytes();
        int valuesPerBlock = encoding.elementsPerBlock();
        long blocks = elements / valuesPerBlock;
        byte[] source = new byte[blockBytes * BLOCKS_PER_BATCH];
        ByteBuffer values = ByteBuffer.allocateDirect(valuesPerBlock * Float.BYTES * BLOCKS_PER_BATCH)
                .order(ByteOrder.LITTLE_ENDIAN);
        boolean kQuant = switch (type) {
            case "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K" -> true;
            default -> false;
        };

        long block = 0L;
        while (block < blocks) {
            checkInterrupted();
            int count = (int) Math.min(BLOCKS_PER_BATCH, blocks - block);
            int bytes = count * blockBytes;
            ByteBuffer packed = ByteBuffer.wrap(source, 0, bytes);
            readFully(input, packed, offset + block * blockBytes);
            values.clear();

            for (int index = 0; index < count; index++) {
                int base = index * blockBytes;
                if (kQuant) {
                    // K decoders use absolute writes so each block has an explicit
                    // output window inside this bounded batch buffer.
                    SafetensorsKQuantizationDecoder.decode(type, source, base, values, index);
                } else if (type.equals("MXFP4") || type.equals("NVFP4")) {
                    SafetensorsFp4QuantizationDecoder.decode(type, source, base, values);
                } else if (type.equals("TQ1_0") || type.equals("TQ2_0")) {
                    SafetensorsTernaryQuantizationDecoder.decode(type, source, base, values);
                } else if (type.startsWith("IQ")) {
                    SafetensorsIqQuantizationDecoder.decode(type, source, base, values);
                } else {
                    SafetensorsScalarQuantizationDecoder.decode(type, source, base, values);
                }
            }

            if (kQuant) {
                values.position(0);
                values.limit(count * valuesPerBlock * Float.BYTES);
            } else {
                values.flip();
            }
            writeFully(output, values);
            block += count;
        }
    }

    private static void readFully(FileChannel channel, ByteBuffer buffer, long position) throws IOException {
        while (buffer.hasRemaining()) {
            int read = channel.read(buffer, position);
            if (read < 0) throw new IOException("Unexpected end of GGUF tensor payload");
            if (read == 0) continue;
            position += read;
        }
    }

    private static void writeFully(WritableByteChannel channel, ByteBuffer buffer) throws IOException {
        while (buffer.hasRemaining()) channel.write(buffer);
    }

    private static void checkInterrupted() throws IOException {
        if (Thread.currentThread().isInterrupted()) {
            throw new IOException("GGUF-to-Safetensors conversion interrupted");
        }
    }

    record TensorEncoding(
            String ggmlType, String safetensorsDtype, int scalarBytes, boolean dequantized, int elementsPerBlock) {
        static TensorEncoding raw(String dtype, int scalarBytes) {
            return new TensorEncoding(dtype, dtype, scalarBytes, false, 1);
        }
        static TensorEncoding dequantized(String type, int blockBytes, int elementsPerBlock) {
            return new TensorEncoding(type, "F32", blockBytes, true, elementsPerBlock);
        }
        long inputBytes(long elements) {
            return dequantized ? Math.multiplyExact(elements / elementsPerBlock, scalarBytes)
                    : Math.multiplyExact(elements, scalarBytes);
        }
        long outputBytes(TensorDescriptor tensor) {
            return outputBytes(tensor.shape().stream().mapToLong(Long::longValue)
                    .reduce(1L, Math::multiplyExact));
        }
        long outputBytes(long elements) {
            return Math.multiplyExact(elements, dequantized ? Float.BYTES : scalarBytes);
        }
    }

}
