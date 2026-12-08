package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeTalkerCheckpointMapperTest {

    @Test
    void mapsAttentionSparseExpertsSharedExpertAndCodecEmbedding() {
        var talker = talkerConfig();
        var mapper = new Qwen3OmniMoeTalkerCheckpointMapper();
        var expected = mapper.expectedTensors(talker);
        var mapping = mapper.mapMetadata(talker, metadata(expected));

        assertEquals(expected.size(), mapping.expectedTensorCount());
        assertEquals(expected.size(), mapping.parameterBindings().size());
        assertArrayEquals(new int[]{16, 6},
                expected.get("talker.model.codec_embedding.weight").shape());
        assertArrayEquals(new int[]{4, 6},
                expected.get("talker.model.layers.0.self_attn.q_proj.weight").shape());
        assertArrayEquals(new int[]{3, 20, 6},
                expected.get("talker.model.layers.0.mlp.experts.gate_up_proj").shape());
        assertArrayEquals(new int[]{3, 6, 10},
                expected.get("talker.model.layers.0.mlp.experts.down_proj").shape());
        assertArrayEquals(new int[]{12, 6},
                expected.get("talker.model.layers.0.mlp.shared_expert.up_proj.weight").shape());
        assertArrayEquals(new int[]{1, 6},
                expected.get("talker.model.layers.0.mlp.shared_expert_gate.weight").shape());
        assertTrue(mapping.parameterBindings().containsKey("talker.model.norm.weight"));
    }

    @Test
    void ignoresOtherTalkerNamespacesButRejectsUnknownModelWeights() {
        var mapper = new Qwen3OmniMoeTalkerCheckpointMapper();
        var expected = mapper.expectedTensors(talkerConfig());
        var metadata = metadata(expected);
        metadata.put("talker.code_predictor.model.norm.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("F16", new long[]{4}));

        assertEquals(expected.size(), mapper.mapMetadata(talkerConfig(), metadata).expectedTensorCount());

        metadata.put("talker.model.unexpected.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("F16", new long[]{1}));
        assertThrows(IllegalArgumentException.class,
                () -> mapper.mapMetadata(talkerConfig(), metadata));
    }

    @Test
    void rejectsMissingWeightsWrongShapesAndUnsupportedDtypes() {
        var mapper = new Qwen3OmniMoeTalkerCheckpointMapper();
        var expected = mapper.expectedTensors(talkerConfig());

        var missing = metadata(expected);
        missing.remove("talker.model.layers.0.mlp.experts.gate_up_proj");
        assertThrows(IllegalArgumentException.class,
                () -> mapper.mapMetadata(talkerConfig(), missing));

        var wrongShape = metadata(expected);
        wrongShape.put("talker.model.layers.0.self_attn.k_proj.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("F16", new long[]{3, 6}));
        assertThrows(IllegalArgumentException.class,
                () -> mapper.mapMetadata(talkerConfig(), wrongShape));

        var unsupported = metadata(expected);
        unsupported.put("talker.model.norm.weight",
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata("I8", new long[]{6}));
        assertThrows(IllegalArgumentException.class,
                () -> mapper.mapMetadata(talkerConfig(), unsupported));
    }

    @Test
    void bindsDecodedTalkerTensorsWithoutCopyingAndLeavesPredictorNamespaceAlone() {
        var mapper = new Qwen3OmniMoeTalkerCheckpointMapper();
        var expected = mapper.expectedTensors(talkerConfig());
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> checkpoint = new LinkedHashMap<>();
            expected.forEach((name, spec) ->
                    checkpoint.put(name, TensorFactory.zeros(backend, toLongShape(spec.shape()))));
            Tensor predictorTensor = TensorFactory.zeros(backend, 4);
            checkpoint.put("talker.code_predictor.model.norm.weight", predictorTensor);
            try {
                Map<String, Tensor> parameters = mapper.mapParameters(talkerConfig(), checkpoint);
                assertEquals(expected.size(), parameters.size());
                assertSame(checkpoint.get("talker.model.codec_embedding.weight"),
                        parameters.get("model.codec_embedding.weight"));
                assertArrayEquals(new long[]{3, 20, 6},
                        parameters.get("model.layers.0.mlp.experts.gate_up_proj").shape().dims());
                assertTrue(checkpoint.containsKey("talker.code_predictor.model.norm.weight"));
            } finally {
                checkpoint.values().forEach(Tensor::release);
            }
        }
    }

    @Test
    void rejectsConfigurationsWithoutTalkerSparseExperts() {
        var valid = talkerConfig();
        var text = valid.text();
        var denseText = new Qwen3OmniMoeConfig.TextConfig(
                text.hiddenSize(), text.intermediateSize(), text.moeIntermediateSize(),
                text.sharedExpertIntermediateSize(), text.layers(), text.attentionHeads(),
                text.keyValueHeads(), text.headDimension(), 0, 0, text.vocabularySize(),
                text.maximumPositions(), text.rmsNormEpsilon(), text.ropeTheta());
        var denseTalker = new Qwen3OmniMoeConfig.TalkerConfig(
                denseText, valid.codePredictor(), valid.codeGroups(), valid.thinkerHiddenSize(),
                valid.acceptedThinkerLayer(), valid.secondsPerChunk(), valid.positionIdsPerSecond());

        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3OmniMoeTalkerCheckpointMapper().expectedTensors(denseTalker));
    }

    private static Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> metadata(
            Map<String, Qwen3OmniMoeTalkerCheckpointMapper.TensorSpec> expected) {
        Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> result =
                new LinkedHashMap<>();
        expected.forEach((name, spec) -> result.put(name,
                new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata(
                        "F16", toLongShape(spec.shape()))));
        return result;
    }

    private static long[] toLongShape(int[] shape) {
        long[] result = new long[shape.length];
        for (int i = 0; i < shape.length; i++) result[i] = shape[i];
        return result;
    }

    private static Qwen3OmniMoeConfig.TalkerConfig talkerConfig() {
        var text = new Qwen3OmniMoeConfig.TextConfig(
                6, 8, 10, 12, 1, 2, 1, 2,
                3, 2, 16, 32, 1.0e-6, 1_000_000.0);
        var predictor = new Qwen3OmniMoeConfig.CodePredictorConfig(
                4, 6, 1, 2, 1, 2, 3, 5);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 3, 8, 1, 1, 1);
    }
}
