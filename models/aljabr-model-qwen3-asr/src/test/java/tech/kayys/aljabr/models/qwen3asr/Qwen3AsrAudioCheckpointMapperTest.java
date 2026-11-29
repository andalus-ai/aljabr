package tech.kayys.aljabr.models.qwen3asr;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.LinkedHashMap;
import java.util.Map;
import org.junit.jupiter.api.Test;

class Qwen3AsrAudioCheckpointMapperTest {
    private final Qwen3AsrAudioCheckpointMapper mapper = new Qwen3AsrAudioCheckpointMapper();
    private final Qwen3AsrConfig.AudioEncoderConfig config =
            new Qwen3AsrConfig.AudioEncoderConfig(8, 4, 1, 2, 1, 8, 2, 6, 2, 16, 8);

    @Test
    void describesCompleteAudioTowerAndMapsExpectedParameters() {
        Map<String, Qwen3AsrAudioCheckpointMapper.TensorSpec> expected = mapper.expectedTensors(config);
        assertEquals(29, expected.size());
        assertEquals("[4, 2]", expected.get(
                Qwen3AsrAudioCheckpointMapper.CHECKPOINT_PREFIX + "conv_out.weight").shapeDescription());

        Map<String, Qwen3AsrAudioCheckpointMapper.TensorMetadata> metadata = metadata(expected);
        metadata.put("thinker.model.embed_tokens.weight",
                new Qwen3AsrAudioCheckpointMapper.TensorMetadata("BF16", new long[]{32, 4}));
        var mapping = mapper.mapMetadata(config, metadata);
        assertEquals(expected.size(), mapping.expectedTensorCount());
        assertEquals(expected.size(), mapping.checkpointTensorCount());
        assertEquals("encoder.layers.0.attention.query.weight",
                mapping.parameterBindings().get(
                        Qwen3AsrAudioCheckpointMapper.CHECKPOINT_PREFIX
                                + "layers.0.self_attn.q_proj.weight"));
    }

    @Test
    void rejectsMissingAudioTensor() {
        Map<String, Qwen3AsrAudioCheckpointMapper.TensorSpec> expected = mapper.expectedTensors(config);
        Map<String, Qwen3AsrAudioCheckpointMapper.TensorMetadata> metadata = metadata(expected);
        metadata.remove(Qwen3AsrAudioCheckpointMapper.CHECKPOINT_PREFIX + "proj2.bias");
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> mapper.mapMetadata(config, metadata));
        assertTrue(error.getMessage().contains("missing="));
    }

    @Test
    void rejectsUnexpectedAudioTensor() {
        Map<String, Qwen3AsrAudioCheckpointMapper.TensorSpec> expected = mapper.expectedTensors(config);
        Map<String, Qwen3AsrAudioCheckpointMapper.TensorMetadata> metadata = metadata(expected);
        metadata.put(Qwen3AsrAudioCheckpointMapper.CHECKPOINT_PREFIX + "mystery.weight",
                new Qwen3AsrAudioCheckpointMapper.TensorMetadata("BF16", new long[]{1}));
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> mapper.mapMetadata(config, metadata));
        assertTrue(error.getMessage().contains("unexpected="));
    }

    @Test
    void rejectsWrongShapeAndUnsupportedDtype() {
        Map<String, Qwen3AsrAudioCheckpointMapper.TensorSpec> expected = mapper.expectedTensors(config);
        Map<String, Qwen3AsrAudioCheckpointMapper.TensorMetadata> wrongShape = metadata(expected);
        wrongShape.put(Qwen3AsrAudioCheckpointMapper.CHECKPOINT_PREFIX + "conv2d1.weight",
                new Qwen3AsrAudioCheckpointMapper.TensorMetadata("BF16", new long[]{2, 1, 1, 9}));
        assertThrows(IllegalArgumentException.class, () -> mapper.mapMetadata(config, wrongShape));

        Map<String, Qwen3AsrAudioCheckpointMapper.TensorMetadata> wrongDtype = metadata(expected);
        wrongDtype.put(Qwen3AsrAudioCheckpointMapper.CHECKPOINT_PREFIX + "conv2d1.weight",
                new Qwen3AsrAudioCheckpointMapper.TensorMetadata("I64", new long[]{2, 1, 3, 3}));
        assertThrows(IllegalArgumentException.class, () -> mapper.mapMetadata(config, wrongDtype));
    }

    private static Map<String, Qwen3AsrAudioCheckpointMapper.TensorMetadata> metadata(
            Map<String, Qwen3AsrAudioCheckpointMapper.TensorSpec> specs) {
        Map<String, Qwen3AsrAudioCheckpointMapper.TensorMetadata> result = new LinkedHashMap<>();
        specs.forEach((name, spec) -> {
            int[] shape = spec.shape();
            long[] dimensions = new long[shape.length];
            for (int i = 0; i < shape.length; i++) dimensions[i] = shape[i];
            result.put(name, new Qwen3AsrAudioCheckpointMapper.TensorMetadata("BF16", dimensions));
        });
        return result;
    }
}
