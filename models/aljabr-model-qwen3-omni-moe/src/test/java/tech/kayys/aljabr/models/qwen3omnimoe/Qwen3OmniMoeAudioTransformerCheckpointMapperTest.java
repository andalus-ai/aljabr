package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class Qwen3OmniMoeAudioTransformerCheckpointMapperTest {
    private static Qwen3OmniMoeConfig.AudioEncoderConfig config() {
        return new Qwen3OmniMoeConfig.AudioEncoderConfig(
                1280, 32, 20, 5120, 128, 2048, 480, 500,
                50, 800, 1500, 0.0);
    }

    @Test
    void mapsAllThirtyTwoLayersAndFinalProjectionHead() {
        var mapper = new Qwen3OmniMoeAudioTransformerCheckpointMapper();
        var expected = mapper.expectedTensors(config());
        assertEquals(518, expected.size());
        assertEquals("audio.layers.0.attention.query.weight",
                expected.get("thinker.audio_tower.layers.0.self_attn.q_proj.weight").parameterName());
        assertArrayEquals(new int[]{1280, 1280},
                expected.get("thinker.audio_tower.layers.31.self_attn.out_proj.weight").shape());
        assertEquals("audio.projection2.bias",
                expected.get("thinker.audio_tower.proj2.bias").parameterName());
        assertArrayEquals(new int[]{2048},
                expected.get("thinker.audio_tower.proj2.bias").shape());
    }

    @Test
    void validatesCompleteMetadataAndDtype() {
        var mapper = new Qwen3OmniMoeAudioTransformerCheckpointMapper();
        Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> metadata =
                new LinkedHashMap<>();
        mapper.expectedTensors(config()).forEach((name, spec) ->
                metadata.put(name, new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata(
                        "BF16", toLongs(spec.shape()))));
        var mapping = mapper.mapMetadata(config(), metadata);
        assertEquals(518, mapping.parameterBindings().size());
        assertEquals(518, mapping.expectedTensorCount());
    }

    @Test
    void rejectsMissingAndIncorrectlyShapedLayerWeights() {
        var mapper = new Qwen3OmniMoeAudioTransformerCheckpointMapper();
        Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> metadata =
                new LinkedHashMap<>();
        mapper.expectedTensors(config()).forEach((name, spec) ->
                metadata.put(name, new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata(
                        "F16", toLongs(spec.shape()))));
        metadata.remove("thinker.audio_tower.layers.7.fc2.bias");
        assertThrows(IllegalArgumentException.class, () -> mapper.mapMetadata(config(), metadata));

        metadata.put("thinker.audio_tower.layers.7.fc2.bias",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("F16", new long[]{1279}));
        assertThrows(IllegalArgumentException.class, () -> mapper.mapMetadata(config(), metadata));
    }

    private static long[] toLongs(int[] values) {
        long[] result = new long[values.length];
        for (int i = 0; i < values.length; i++) result[i] = values[i];
        return result;
    }
}
