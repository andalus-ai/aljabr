package tech.kayys.aljabr.models.qwen3asr;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.LinkedHashMap;
import java.util.Map;
import org.junit.jupiter.api.Test;

class Qwen3AsrTextCheckpointMapperTest {
    private final Qwen3AsrTextCheckpointMapper mapper = new Qwen3AsrTextCheckpointMapper();
    private final Qwen3AsrConfig.TextDecoderConfig config =
            new Qwen3AsrConfig.TextDecoderConfig(8, 16, 1, 2, 1, 4, 32, 128, 1.0e-6, 1.0e6);

    @Test
    void mapsGroupedQueryAttentionAndTiedEmbeddingCheckpoint() {
        Map<String, Qwen3AsrTextCheckpointMapper.TensorSpec> expected =
                mapper.expectedTensors(config, true);
        assertTrue(expected.containsKey("thinker.model.layers.0.self_attn.k_proj.weight"));
        assertEquals("[4, 8]", expected.get(
                "thinker.model.layers.0.self_attn.k_proj.weight").shapeDescription());
        assertFalse(expected.containsKey("thinker.model.lm_head.weight"));

        Map<String, Qwen3AsrTextCheckpointMapper.TensorMetadata> metadata = new LinkedHashMap<>();
        expected.forEach((name, spec) -> metadata.put(name,
                new Qwen3AsrTextCheckpointMapper.TensorMetadata("F16",
                        java.util.Arrays.stream(spec.shape()).asLongStream().toArray())));
        var mapping = mapper.mapMetadata(config, true, metadata);
        assertEquals(expected.size(), mapping.parameterBindings().size());
        assertTrue(mapping.tiedEmbeddings());
    }

    @Test
    void requiresSeparateHeadWhenEmbeddingsAreUntied() {
        Map<String, Qwen3AsrTextCheckpointMapper.TensorSpec> expected =
                mapper.expectedTensors(config, false);
        assertTrue(expected.containsKey("thinker.model.lm_head.weight"));
        Map<String, Qwen3AsrTextCheckpointMapper.TensorMetadata> metadata = new LinkedHashMap<>();
        expected.forEach((name, spec) -> metadata.put(name,
                new Qwen3AsrTextCheckpointMapper.TensorMetadata("BF16",
                        java.util.Arrays.stream(spec.shape()).asLongStream().toArray())));
        assertEquals(expected.size(), mapper.mapMetadata(config, false, metadata)
                .parameterBindings().size());
    }

    @Test
    void rejectsIncorrectGroupedQueryProjectionShape() {
        Map<String, Qwen3AsrTextCheckpointMapper.TensorSpec> expected =
                mapper.expectedTensors(config, true);
        Map<String, Qwen3AsrTextCheckpointMapper.TensorMetadata> metadata = new LinkedHashMap<>();
        expected.forEach((name, spec) -> metadata.put(name,
                new Qwen3AsrTextCheckpointMapper.TensorMetadata("F32",
                        java.util.Arrays.stream(spec.shape()).asLongStream().toArray())));
        metadata.put("thinker.model.layers.0.self_attn.k_proj.weight",
                new Qwen3AsrTextCheckpointMapper.TensorMetadata("F32", new long[]{8, 8}));
        assertThrows(IllegalArgumentException.class, () -> mapper.mapMetadata(config, true, metadata));
    }
}
