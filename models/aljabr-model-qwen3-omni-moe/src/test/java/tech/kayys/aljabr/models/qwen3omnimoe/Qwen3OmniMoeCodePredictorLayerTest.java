package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeCodePredictorLayerTest {

    @Test
    void composesQwenPreNormGqaRopeAndGatedSiluResidualBlock() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            Qwen3OmniMoeCodePredictorLayer layer =
                    new Qwen3OmniMoeCodePredictorLayer(talkerConfig(), 0, parameters);
            try (layer;
                 Tensor input = TensorFactory.of(
                         new float[]{1, 0, 0, 1, 0, 1, 1, 0}, backend, 2, 4);
                 Tensor output = layer.forward(input)) {
                assertArrayEquals(new long[]{2, 4}, output.shape().dims());
                for (float value : output.toFloatArray()) {
                    assertTrue(Float.isFinite(value));
                }
                assertTrue(Math.abs(output.toFloatArray()[0] - input.toFloatArray()[0]) > 1.0e-4f);
            }
        }
    }

    @Test
    void rejectsCheckpointProjectionShapeMismatchBeforeBuildingModules() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            parameters.get("code_predictor.model.layers.0.self_attn.k_proj.weight").release();
            parameters.put("code_predictor.model.layers.0.self_attn.k_proj.weight",
                    TensorFactory.zeros(backend, 3, 4));
            assertThrows(IllegalArgumentException.class,
                    () -> new Qwen3OmniMoeCodePredictorLayer(talkerConfig(), 0, parameters));
            parameters.values().forEach(Tensor::release);
        }
    }

    @Test
    void rejectsOutOfRangeLayerIndex() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            assertThrows(IllegalArgumentException.class,
                    () -> new Qwen3OmniMoeCodePredictorLayer(talkerConfig(), 1, parameters));
            parameters.values().forEach(Tensor::release);
        }
    }

    private static Map<String, Tensor> parameters(CpuBackend backend) {
        String prefix = "code_predictor.model.layers.0.";
        Map<String, Tensor> result = new LinkedHashMap<>();
        result.put(prefix + "input_layernorm.weight", TensorFactory.ones(backend, 4));
        result.put(prefix + "self_attn.q_proj.weight", TensorFactory.zeros(backend, 4, 4));
        result.put(prefix + "self_attn.k_proj.weight", TensorFactory.zeros(backend, 2, 4));
        result.put(prefix + "self_attn.v_proj.weight",
                TensorFactory.of(new float[]{1, 0, 0, 0, 0, 1, 0, 0}, backend, 2, 4));
        result.put(prefix + "self_attn.q_norm.weight", TensorFactory.ones(backend, 2));
        result.put(prefix + "self_attn.k_norm.weight", TensorFactory.ones(backend, 2));
        result.put(prefix + "self_attn.o_proj.weight",
                TensorFactory.of(new float[]{1, 0, 0, 0, 0, 1, 0, 0,
                        0, 0, 1, 0, 0, 0, 0, 1}, backend, 4, 4));
        result.put(prefix + "post_attention_layernorm.weight", TensorFactory.ones(backend, 4));
        result.put(prefix + "mlp.gate_proj.weight", TensorFactory.zeros(backend, 6, 4));
        result.put(prefix + "mlp.up_proj.weight", TensorFactory.zeros(backend, 6, 4));
        result.put(prefix + "mlp.down_proj.weight", TensorFactory.zeros(backend, 4, 6));
        return result;
    }

    private static Qwen3OmniMoeConfig.TalkerConfig talkerConfig() {
        Qwen3OmniMoeConfig.TextConfig text = new Qwen3OmniMoeConfig.TextConfig(
                4, 6, 0, 0, 1, 2, 1, 2,
                0, 0, 32, 16, 1.0e-6, 1_000_000.0);
        Qwen3OmniMoeConfig.CodePredictorConfig predictor =
                new Qwen3OmniMoeConfig.CodePredictorConfig(4, 6, 1, 2, 1, 2, 2, 8);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 2, 4, 1, 1, 1);
    }
}
