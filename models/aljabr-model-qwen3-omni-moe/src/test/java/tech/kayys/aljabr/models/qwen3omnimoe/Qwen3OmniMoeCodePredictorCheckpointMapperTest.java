package tech.kayys.aljabr.models.qwen3omnimoe;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class Qwen3OmniMoeCodePredictorCheckpointMapperTest {

    @Test
    void mapsEveryResidualCodebookEmbeddingAndPredictionHead() {
        var talker = talkerConfig();
        var mapper = new Qwen3OmniMoeCodePredictorCheckpointMapper();
        var expected = mapper.expectedTensors(talker);
        var metadata = metadata(expected);

        var mapping = mapper.mapMetadata(talker, metadata);

        assertEquals(expected.size(), mapping.expectedTensorCount());
        assertEquals(expected.size(), mapping.parameterBindings().size());
        assertTrue(mapping.parameterBindings().containsKey(
                "talker.code_predictor.model.codec_embedding.0.weight"));
        assertArrayEquals(new int[]{2048, 2048},
                expected.get("talker.code_predictor.model.codec_embedding.0.weight").shape());
        assertArrayEquals(new int[]{1024, 2048},
                expected.get("talker.code_predictor.small_to_mtp_projection.weight").shape());
        assertTrue(mapping.parameterBindings().containsKey(
                "talker.code_predictor.lm_head.2.weight"));
        assertEquals("code_predictor.model.layers.0.self_attn.q_norm.weight",
                mapping.parameterBindings().get(
                        "talker.code_predictor.model.layers.0.self_attn.q_norm.weight"));
    }

    @Test
    void rejectsMissingCodebookProjection() {
        var talker = talkerConfig();
        var mapper = new Qwen3OmniMoeCodePredictorCheckpointMapper();
        var metadata = metadata(mapper.expectedTensors(talker));
        metadata.remove("talker.code_predictor.lm_head.1.weight");

        assertThrows(IllegalArgumentException.class, () -> mapper.mapMetadata(talker, metadata));
    }

    @Test
    void rejectsWrongAttentionProjectionShape() {
        var talker = talkerConfig();
        var mapper = new Qwen3OmniMoeCodePredictorCheckpointMapper();
        var metadata = metadata(mapper.expectedTensors(talker));
        metadata.put("talker.code_predictor.model.layers.0.self_attn.k_proj.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("F16", new long[]{512, 1024}));

        assertThrows(IllegalArgumentException.class, () -> mapper.mapMetadata(talker, metadata));
    }

    @Test
    void rejectsUnsupportedDtypeAndUnexpectedPredictorTensor() {
        var talker = talkerConfig();
        var mapper = new Qwen3OmniMoeCodePredictorCheckpointMapper();
        var unsupported = metadata(mapper.expectedTensors(talker));
        unsupported.put("talker.code_predictor.model.norm.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("I8", new long[]{64}));
        assertThrows(IllegalArgumentException.class, () -> mapper.mapMetadata(talker, unsupported));

        var unexpected = metadata(mapper.expectedTensors(talker));
        unexpected.put("talker.code_predictor.unrecognized.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("F16", new long[]{1}));
        assertThrows(IllegalArgumentException.class, () -> mapper.mapMetadata(talker, unexpected));
    }

    @Test
    void bindsDecodedCheckpointTensorsToPredictorParameterNamesWithoutCopying() {
        var talker = smallTalkerConfig();
        var mapper = new Qwen3OmniMoeCodePredictorCheckpointMapper();
        var expected = mapper.expectedTensors(talker);
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> checkpoint = new LinkedHashMap<>();
            expected.forEach((name, spec) -> checkpoint.put(name,
                    TensorFactory.zeros(backend, toLongShape(spec.shape()))));
            try {
                Map<String, Tensor> parameters = mapper.mapParameters(talker, checkpoint);
                assertEquals(expected.size(), parameters.size());
                assertTrue(parameters.containsKey("code_predictor.model.codec_embedding.0.weight"));
                assertSame(checkpoint.get("talker.code_predictor.model.codec_embedding.0.weight"),
                        parameters.get("code_predictor.model.codec_embedding.0.weight"));
                assertArrayEquals(new long[]{5, 6},
                        parameters.get("code_predictor.model.codec_embedding.0.weight").shape().dims());
            } finally {
                checkpoint.values().forEach(Tensor::release);
            }
        }
    }

    @Test
    void rejectsIncompleteDecodedCheckpointTensorSet() {
        var talker = smallTalkerConfig();
        var mapper = new Qwen3OmniMoeCodePredictorCheckpointMapper();
        var expected = mapper.expectedTensors(talker);
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> checkpoint = new LinkedHashMap<>();
            expected.forEach((name, spec) -> checkpoint.put(name,
                    TensorFactory.zeros(backend, toLongShape(spec.shape()))));
            Tensor removed = checkpoint.remove("talker.code_predictor.model.norm.weight");
            try {
                assertThrows(IllegalArgumentException.class,
                        () -> mapper.mapParameters(talker, checkpoint));
            } finally {
                checkpoint.values().forEach(Tensor::release);
                removed.release();
            }
        }
    }

    private static long[] toLongShape(int[] shape) {
        long[] result = new long[shape.length];
        for (int i = 0; i < shape.length; i++) result[i] = shape[i];
        return result;
    }

    private static Qwen3OmniMoeConfig.TalkerConfig smallTalkerConfig() {
        var text = new Qwen3OmniMoeConfig.TextConfig(
                6, 8, 0, 0, 1, 2, 1, 2,
                0, 0, 16, 32, 1.0e-6, 1_000_000.0);
        var predictor = new Qwen3OmniMoeConfig.CodePredictorConfig(
                4, 6, 1, 2, 1, 2, 3, 5);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 3, 8, 1, 1, 1);
    }

    private static Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> metadata(
            Map<String, Qwen3OmniMoeCodePredictorCheckpointMapper.TensorSpec> expected) {
        Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> result =
                new LinkedHashMap<>();
        expected.forEach((name, spec) -> {
            long[] shape = new long[spec.shape().length];
            for (int i = 0; i < shape.length; i++) shape[i] = spec.shape()[i];
            result.put(name, new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("BF16", shape));
        });
        return result;
    }

    private static Qwen3OmniMoeConfig.TalkerConfig talkerConfig() {
        var text = new Qwen3OmniMoeConfig.TextConfig(
                2048, 2048, 384, 768, 20, 16, 2, 128,
                128, 6, 3072, 65536, 1.0e-6, 1_000_000.0);
        var predictor = new Qwen3OmniMoeConfig.CodePredictorConfig(
                1024, 3072, 2, 16, 8, 128, 4, 2048);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 4, 2048, 18, 2, 25);
    }
}
