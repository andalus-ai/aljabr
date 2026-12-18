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

class Qwen3OmniMoeTalkerDecoderLayerTest {

    @Test
    void composesPreNormGqaRopeResidualAndSparseMoe() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            Qwen3OmniMoeTalkerDecoderLayer layer =
                    new Qwen3OmniMoeTalkerDecoderLayer(talkerConfig(), 0, parameters);
            try (layer;
                 Tensor input = TensorFactory.of(new float[]{
                         1, 0, 0, 1,
                         0, 1, 1, 0
                 }, backend, 2, 4);
                 Tensor output = layer.forward(input)) {
                assertArrayEquals(new long[]{2, 4}, output.shape().dims());
                for (float value : output.toFloatArray()) assertTrue(Float.isFinite(value));
                assertTrue(Math.abs(output.toFloatArray()[0] - input.toFloatArray()[0]) > 1.0e-4f);
            }
        }
    }

    @Test
    void acceptsExplicitPositionsAndRejectsMismatchedPositionCount() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            Qwen3OmniMoeTalkerDecoderLayer layer =
                    new Qwen3OmniMoeTalkerDecoderLayer(talkerConfig(), 0, parameters);
            try (layer;
                 Tensor input = TensorFactory.of(new float[]{1, 0, 0, 1}, backend, 1, 4);
                 Tensor output = layer.forward(input, new long[]{3})) {
                assertArrayEquals(new long[]{1, 4}, output.shape().dims());
                assertThrows(IllegalArgumentException.class,
                        () -> layer.forward(input, new long[]{0, 1}));
            }
        }
    }

    private static Map<String, Tensor> parameters(CpuBackend backend) {
        String prefix = "model.layers.0.";
        Map<String, Tensor> result = new LinkedHashMap<>();
        result.put(prefix + "input_layernorm.weight", TensorFactory.ones(backend, 4));
        result.put(prefix + "self_attn.q_proj.weight",
                TensorFactory.of(new float[]{
                        1, 0, 0, 0,
                        0, 1, 0, 0,
                        0, 0, 1, 0,
                        0, 0, 0, 1
                }, backend, 4, 4));
        result.put(prefix + "self_attn.k_proj.weight",
                TensorFactory.of(new float[]{1, 0, 0, 0, 0, 1, 0, 0}, backend, 2, 4));
        result.put(prefix + "self_attn.v_proj.weight",
                TensorFactory.of(new float[]{1, 0, 0, 0, 0, 1, 0, 0}, backend, 2, 4));
        result.put(prefix + "self_attn.q_norm.weight", TensorFactory.ones(backend, 2));
        result.put(prefix + "self_attn.k_norm.weight", TensorFactory.ones(backend, 2));
        result.put(prefix + "self_attn.o_proj.weight",
                TensorFactory.of(new float[]{
                        1, 0, 0, 0,
                        0, 1, 0, 0,
                        0, 0, 0, 0,
                        0, 0, 0, 0
                }, backend, 4, 4));
        result.put(prefix + "post_attention_layernorm.weight", TensorFactory.ones(backend, 4));
        result.put(prefix + "mlp.gate.weight",
                TensorFactory.of(new float[]{2, 0, 0, 0, 0, 2, 0, 0}, backend, 2, 4));
        result.put(prefix + "mlp.experts.gate_up_proj",
                TensorFactory.of(new float[]{
                        1, 0, 0, 0, 0, 1, 0, 0,
                        1, 0, 0, 0, 0, 1, 0, 0,
                        1, 0, 0, 0, 0, 1, 0, 0,
                        1, 0, 0, 0, 0, 1, 0, 0
                }, backend, 2, 4, 4));
        result.put(prefix + "mlp.experts.down_proj",
                TensorFactory.of(new float[]{
                        1, 0,
                        0, 1,
                        0, 0,
                        0, 0,
                        1, 0,
                        0, 1,
                        0, 0,
                        0, 0
                }, backend, 2, 4, 2));
        result.put(prefix + "mlp.shared_expert.gate_proj.weight",
                TensorFactory.of(new float[]{
                        1, 0, 0, 0,
                        0, 1, 0, 0,
                        0, 0, 1, 0
                }, backend, 3, 4));
        result.put(prefix + "mlp.shared_expert.up_proj.weight",
                TensorFactory.of(new float[]{
                        1, 0, 0, 0,
                        0, 1, 0, 0,
                        0, 0, 1, 0
                }, backend, 3, 4));
        result.put(prefix + "mlp.shared_expert.down_proj.weight",
                TensorFactory.of(new float[]{
                        1, 0, 0,
                        0, 1, 0,
                        0, 0, 1,
                        0, 0, 0
                }, backend, 4, 3));
        result.put(prefix + "mlp.shared_expert_gate.weight",
                TensorFactory.zeros(backend, 1, 4));
        return result;
    }

    private static Qwen3OmniMoeConfig.TalkerConfig talkerConfig() {
        Qwen3OmniMoeConfig.TextConfig text = new Qwen3OmniMoeConfig.TextConfig(
                4, 6, 2, 3, 1, 2, 1, 2,
                2, 1, 16, 16, 1.0e-6, 1_000_000.0);
        Qwen3OmniMoeConfig.CodePredictorConfig predictor =
                new Qwen3OmniMoeConfig.CodePredictorConfig(4, 6, 1, 2, 1, 2, 2, 8);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 2, 4, 1, 1, 1);
    }
}
