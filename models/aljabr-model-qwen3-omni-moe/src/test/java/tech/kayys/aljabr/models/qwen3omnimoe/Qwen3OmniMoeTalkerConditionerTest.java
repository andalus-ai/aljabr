package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeTalkerConditionerTest {
    @Test
    void selectsConfiguredThinkerLayerAndPreservesMixedTokenOrder() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeConfig.TalkerConfig config = config(1);
            Qwen3OmniMoeTalkerInputProjections projections =
                    new Qwen3OmniMoeTalkerInputProjections(config, parameters(backend));
            try (Qwen3OmniMoeTalkerConditioner conditioner =
                         new Qwen3OmniMoeTalkerConditioner(config, projections)) {
                Tensor embeddingState = TensorFactory.full(9f, backend, 3, 3);
                Tensor acceptedState = TensorFactory.full(1f, backend, 3, 3);
                Tensor unacceptedState = TensorFactory.full(10f, backend, 3, 3);
                Tensor embeddings = TensorFactory.zeros(backend, 3, 3);
                try {
                    Tensor result = conditioner.condition(
                            List.of(embeddingState, acceptedState, unacceptedState),
                            embeddings, new byte[]{0, 1, 0});
                    try {
                        assertEquals(3, result.shape().dim(0));
                        assertEquals(6, result.shape().dim(1));
                        float[] values = result.toFloatArray();
                        assertEquals(2f, values[0], 1.0e-5f);
                        assertEquals(2f, values[6], 1.0e-5f);
                        assertTrue(values[6] < 20f,
                                "multimodal row should use accepted layer 1, not layer 2");
                        assertEquals(2f, values[12], 1.0e-5f);
                    } finally {
                        result.release();
                    }
                } finally {
                    embeddingState.release();
                    acceptedState.release();
                    unacceptedState.release();
                    embeddings.release();
                }
            }
        }
    }

    @Test
    void rejectsInvalidMaskAndMissingAcceptedLayer() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeConfig.TalkerConfig config = config(1);
            Qwen3OmniMoeTalkerInputProjections projections =
                    new Qwen3OmniMoeTalkerInputProjections(config, parameters(backend));
            try (Qwen3OmniMoeTalkerConditioner conditioner =
                         new Qwen3OmniMoeTalkerConditioner(config, projections)) {
                Tensor embeddingState = TensorFactory.zeros(backend, 2, 3);
                Tensor hiddenState = TensorFactory.zeros(backend, 2, 3);
                try {
                    assertThrows(IllegalArgumentException.class,
                            () -> conditioner.condition(List.of(embeddingState, hiddenState),
                                    embeddingState, new byte[]{0, 2}));
                } finally {
                    embeddingState.release();
                    hiddenState.release();
                }
            }

            Qwen3OmniMoeConfig.TalkerConfig unavailableConfig = config(2);
            Qwen3OmniMoeTalkerInputProjections unavailableProjections =
                    new Qwen3OmniMoeTalkerInputProjections(unavailableConfig, parameters(backend));
            try (Qwen3OmniMoeTalkerConditioner conditioner =
                         new Qwen3OmniMoeTalkerConditioner(unavailableConfig, unavailableProjections)) {
                Tensor embeddingState = TensorFactory.zeros(backend, 2, 3);
                Tensor hiddenState = TensorFactory.zeros(backend, 2, 3);
                try {
                    assertThrows(IllegalArgumentException.class,
                            () -> conditioner.condition(List.of(embeddingState, hiddenState),
                                    embeddingState, new byte[]{0, 1}));
                } finally {
                    embeddingState.release();
                    hiddenState.release();
                }
            }
        }
    }

    private static Map<String, Tensor> parameters(CpuBackend backend) {
        java.util.Map<String, Tensor> result = new java.util.LinkedHashMap<>();
        for (String prefix : new String[]{"text_projection", "hidden_projection"}) {
            boolean text = prefix.equals("text_projection");
            result.put(prefix + ".linear_fc1.weight",
                    TensorFactory.full(text ? 0f : 1f, backend, 4, 3));
            result.put(prefix + ".linear_fc1.bias", TensorFactory.zeros(backend, 4));
            result.put(prefix + ".linear_fc2.weight",
                    TensorFactory.full(text ? 0f : 1f, backend, 6, 4));
            result.put(prefix + ".linear_fc2.bias",
                    TensorFactory.full(text ? 2f : 0f, backend, 6));
        }
        return result;
    }

    private static Qwen3OmniMoeConfig.TalkerConfig config(int acceptedLayer) {
        Qwen3OmniMoeConfig.TextConfig text = new Qwen3OmniMoeConfig.TextConfig(
                6, 4, 2, 3, 1, 2, 1, 2, 2, 1, 16, 32, 1.0e-6, 1_000_000.0);
        Qwen3OmniMoeConfig.CodePredictorConfig predictor =
                new Qwen3OmniMoeConfig.CodePredictorConfig(4, 6, 1, 2, 1, 2, 2, 8);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 2, 3, acceptedLayer, 1, 1);
    }
}
