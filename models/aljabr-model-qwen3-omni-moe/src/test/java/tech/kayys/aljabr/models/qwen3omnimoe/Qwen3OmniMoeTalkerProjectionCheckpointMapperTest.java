package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeTalkerProjectionCheckpointMapperTest {
    @Test
    void mapsBothProjectionNamespacesWithExpectedShapes() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeConfig.TalkerConfig config = config();
            Qwen3OmniMoeTalkerProjectionCheckpointMapper mapper =
                    new Qwen3OmniMoeTalkerProjectionCheckpointMapper();
            Map<String, Tensor> mapped = mapper.mapParameters(config, tensors(backend));
            assertEquals(8, mapped.size());
            assertArrayEquals(new int[]{4, 3},
                    mapper.expectedTensors(config).get("text_projection.linear_fc1.weight").shape());
            assertArrayEquals(new int[]{6, 4},
                    mapper.expectedTensors(config).get("hidden_projection.linear_fc2.weight").shape());
        }
    }

    @Test
    void rejectsMissingAndMismatchedProjectionParameters() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeTalkerProjectionCheckpointMapper mapper =
                    new Qwen3OmniMoeTalkerProjectionCheckpointMapper();
            Map<String, Tensor> missing = tensors(backend);
            missing.remove("hidden_projection.linear_fc2.bias");
            assertThrows(IllegalArgumentException.class, () -> mapper.mapParameters(config(), missing));

            Map<String, Tensor> wrongShape = tensors(backend);
            wrongShape.put("text_projection.linear_fc1.weight", TensorFactory.zeros(backend, 5, 3));
            assertThrows(IllegalArgumentException.class, () -> mapper.mapParameters(config(), wrongShape));
        }
    }

    private static Map<String, Tensor> tensors(CpuBackend backend) {
        Map<String, Tensor> tensors = new LinkedHashMap<>();
        for (String prefix : new String[]{"text_projection", "hidden_projection"}) {
            tensors.put(prefix + ".linear_fc1.weight", TensorFactory.zeros(backend, 4, 3));
            tensors.put(prefix + ".linear_fc1.bias", TensorFactory.zeros(backend, 4));
            tensors.put(prefix + ".linear_fc2.weight", TensorFactory.zeros(backend, 6, 4));
            tensors.put(prefix + ".linear_fc2.bias", TensorFactory.zeros(backend, 6));
        }
        return tensors;
    }

    private static Qwen3OmniMoeConfig.TalkerConfig config() {
        Qwen3OmniMoeConfig.TextConfig text = new Qwen3OmniMoeConfig.TextConfig(
                6, 4, 2, 3, 1, 2, 1, 2, 2, 1, 16, 32, 1.0e-6, 1_000_000.0);
        Qwen3OmniMoeConfig.CodePredictorConfig predictor =
                new Qwen3OmniMoeConfig.CodePredictorConfig(4, 6, 1, 2, 1, 2, 2, 8);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 2, 3, 1, 1, 1);
    }
}
