package tech.kayys.aljabr.converter.java.gguf;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.gguf.core.GGUFTensorInfo;
import tech.kayys.aljabr.gguf.core.GgufMetaValue;
import tech.kayys.aljabr.gguf.core.GgufModel;
import tech.kayys.aljabr.gguf.loader.GGUFModel;
import tech.kayys.aljabr.gguf.loader.GGUFParser;
import tech.kayys.aljabr.gguf.loader.GGUFReader;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GgufWriterCanonicalParserTest {

    @TempDir
    Path temporaryDirectory;

    @Test
    void writesFileReadableByCanonicalStructuralParser() throws Exception {
        GgufModel source = new GgufModel();
        source.addMeta("general.architecture", GgufMetaValue.ofString("llama"));
        source.addMeta("general.name", GgufMetaValue.ofString("canonical-parser-fixture"));
        source.addMeta("llama.block_count", GgufMetaValue.ofUInt32(2));
        source.addMeta("llama.embedding_length", GgufMetaValue.ofUInt32(8));

        byte[] tensorData = ByteBuffer.allocate(8 * 4 * Float.BYTES)
                .order(ByteOrder.LITTLE_ENDIAN)
                .put(new byte[8 * 4 * Float.BYTES])
                .array();
        source.addTensor(new GGUFTensorInfo("token_embd.weight", new long[]{8, 4}, GgmlType.F32, 0));
        source.setTensorData(Arrays.copyOf(tensorData, 128));

        Path output = temporaryDirectory.resolve("writer-output.gguf");
        GgufWriter.write(source, output);

        try (GGUFReader reader = new GGUFReader(output)) {
            GGUFModel parsed = new GGUFParser().parse(reader.segment(), reader.arena());

            assertEquals(3, parsed.version());
            assertEquals("llama", parsed.metadata().get("general.architecture"));
            assertEquals("canonical-parser-fixture", parsed.metadata().get("general.name"));
            assertEquals(2L, ((Number) parsed.metadata().get("llama.block_count")).longValue());
            assertEquals(1, parsed.tensors().size());

            var tensor = parsed.tensors().getFirst();
            assertEquals("token_embd.weight", tensor.name());
            assertEquals(GgmlType.F32.id, tensor.typeId());
            assertEquals(8L, tensor.shape()[0]);
            assertEquals(4L, tensor.shape()[1]);
            assertEquals(128L, tensor.sizeInBytes());
            assertTrue(parsed.dataStart() >= 0);
            assertTrue(parsed.dataStart() % 32 == 0);
        }
    }
}
