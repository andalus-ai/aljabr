package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class Qwen3OmniMoeAudioConv2dCheckpointMapperTest {
    private static Qwen3OmniMoeConfig.AudioEncoderConfig config() {
        return new Qwen3OmniMoeConfig.AudioEncoderConfig(
                1280, 32, 20, 5120, 128, 2048, 480, 500,
                50, 800, 1500, 0.0);
    }

    @Test
    void declaresPublishedCheckpointNamesAndProjectionGeometry() {
        var expected = new Qwen3OmniMoeAudioConv2dCheckpointMapper().expectedTensors(config());

        assertEquals(7, expected.size());
        assertArrayEquals(new int[]{480, 1, 3, 3},
                expected.get("thinker.audio_tower.conv2d1.weight").shape());
        assertArrayEquals(new int[]{480, 480, 3, 3},
                expected.get("thinker.audio_tower.conv2d3.weight").shape());
        assertArrayEquals(new int[]{1280, 7680},
                expected.get("thinker.audio_tower.conv_out.weight").shape());
        assertEquals("audio.projection.weight",
                expected.get("thinker.audio_tower.conv_out.weight").parameterName());
    }

    @Test
    void validatesConvStemWhileIgnoringOtherAudioTowerComponents() {
        var mapper = new Qwen3OmniMoeAudioConv2dCheckpointMapper();
        var mapping = mapper.mapMetadata(config(), metadata());

        assertEquals(7, mapping.expectedTensorCount());
        assertEquals(7, mapping.parameterBindings().size());
        assertTrue(mapping.parameterBindings().containsKey(
                "thinker.audio_tower.conv2d2.bias"));
    }

    @Test
    void rejectsMissingConvolutionTensor() {
        var metadata = metadata();
        metadata.remove("thinker.audio_tower.conv2d3.bias");
        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3OmniMoeAudioConv2dCheckpointMapper().mapMetadata(config(), metadata));
    }

    @Test
    void rejectsIncorrectProjectionShape() {
        var metadata = metadata();
        metadata.put("thinker.audio_tower.conv_out.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("BF16", new long[]{8, 7679}));
        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3OmniMoeAudioConv2dCheckpointMapper().mapMetadata(config(), metadata));
    }

    @Test
    void rejectsUnexpectedConvStemTensor() {
        var metadata = metadata();
        metadata.put("thinker.audio_tower.conv2d4.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata(
                        "BF16", new long[]{480, 480, 3, 3}));
        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3OmniMoeAudioConv2dCheckpointMapper().mapMetadata(config(), metadata));
    }

    private static Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> metadata() {
        Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> result =
                new LinkedHashMap<>();
        put(result, "conv2d1.weight", "BF16", 480, 1, 3, 3);
        put(result, "conv2d1.bias", "BF16", 480);
        put(result, "conv2d2.weight", "BF16", 480, 480, 3, 3);
        put(result, "conv2d2.bias", "BF16", 480);
        put(result, "conv2d3.weight", "BF16", 480, 480, 3, 3);
        put(result, "conv2d3.bias", "BF16", 480);
        put(result, "conv_out.weight", "BF16", 1280, 7680);
        result.put("thinker.audio_tower.layers.0.self_attn.q_proj.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata(
                        "BF16", new long[]{1280, 1280}));
        return result;
    }

    private static void put(Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> target,
            String suffix, String dtype, long... shape) {
        target.put("thinker.audio_tower." + suffix,
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata(dtype, shape));
    }
}
