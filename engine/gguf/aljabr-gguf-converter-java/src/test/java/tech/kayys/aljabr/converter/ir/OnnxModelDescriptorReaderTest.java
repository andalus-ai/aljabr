package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.PayloadReference;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import static org.junit.jupiter.api.Assertions.*;

class OnnxModelDescriptorReaderTest {
    @TempDir Path temp;

    @Test void readsGraphTopologyAndRetainsRawTensorPayloadAsFileRange() throws Exception {
        byte[] payload = new byte[] {1,2,3,4,5,6,7,8};
        byte[] tensor = concat(
                bytesField(1, concat(varint(2), varint(3))),
                varintField(2, 1),
                stringField(8, "weight"),
                bytesField(9, payload));
        byte[] node = concat(stringField(1, "input"), stringField(1, "weight"),
                stringField(2, "output"), stringField(3, "matmul"), stringField(4, "MatMul"));
        byte[] graph = concat(stringField(2, "tiny"), bytesField(1, node), bytesField(5, tensor));
        byte[] model = concat(varintField(1, 9), stringField(2, "aljabr-test"),
                bytesField(7, graph), bytesField(8, concat(stringField(1, ""), varintField(2, 18))));
        Path file = temp.resolve("tiny.onnx");
        Files.write(file, model);

        ModelDescriptor descriptor = new OnnxModelDescriptorReader().read(file);

        assertEquals("ONNX", descriptor.sourceFormat());
        assertEquals("aljabr-test", descriptor.metadata().get("onnx.producer_name"));
        assertEquals(1, descriptor.tensors().size());
        var weight = descriptor.tensors().getFirst();
        assertEquals("weight", weight.name());
        assertEquals("f32", weight.dataType());
        assertEquals(Arrays.asList(2L, 3L), weight.shape());
        PayloadReference ref = assertDoesNotThrow(weight::payload);
        assertNotNull(ref);
        assertEquals(PayloadReference.OffsetBasis.CONTAINER, ref.offsetBasis());
        assertArrayEquals(payload, Arrays.copyOfRange(Files.readAllBytes(file),
                Math.toIntExact(ref.offset()), Math.toIntExact(ref.offset() + ref.length())));

        var graphDescriptor = descriptor.graphCollection().orElseThrow().graphs().getFirst();
        assertEquals("tiny", graphDescriptor.id());
        assertEquals(1, graphDescriptor.operations().size());
        assertEquals("MatMul", graphDescriptor.operations().getFirst().operation());
        assertEquals(java.util.List.of("input"), graphDescriptor.operations().getFirst().inputs().get("input_0"));
        assertEquals("output", graphDescriptor.operations().getFirst().outputs().get("output_0"));
    }

    @Test void rejectsTruncatedNestedMessages() throws Exception {
        Path file = temp.resolve("truncated.onnx");
        Files.write(file, new byte[] {0x3a, 0x05, 0x01});
        assertThrows(IOException.class, () -> new OnnxModelDescriptorReader().read(file));
    }

    private static byte[] stringField(int field, String value) {
        return bytesField(field, value.getBytes(java.nio.charset.StandardCharsets.UTF_8));
    }
    private static byte[] bytesField(int field, byte[] value) {
        return concat(varint(((long) field << 3) | 2), varint(value.length), value);
    }
    private static byte[] varintField(int field, long value) {
        return concat(varint((long) field << 3), varint(value));
    }
    private static byte[] varint(long value) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        while ((value & ~0x7fL) != 0) { out.write((int) (value & 0x7f) | 0x80); value >>>= 7; }
        out.write((int) value);
        return out.toByteArray();
    }
    private static byte[] concat(byte[]... values) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (byte[] value : values) out.writeBytes(value);
        return out.toByteArray();
    }
}
