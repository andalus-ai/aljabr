package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeTalkerSparseMoeBlockTest {

    @Test
    void dispatchesSelectedExpertsAndAddsGatedSharedExpert() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            Qwen3OmniMoeTalkerSparseMoeBlock block =
                    new Qwen3OmniMoeTalkerSparseMoeBlock(talkerConfig(), 0, parameters);
            try (block;
                 Tensor input = TensorFactory.of(new float[]{1, 0, 0, 1}, backend, 2, 2);
                 Tensor output = block.forward(input)) {
                assertArrayEquals(new long[]{2, 2}, output.shape().dims());
                float[] values = output.toFloatArray();
                for (float value : values) assertTrue(Float.isFinite(value));
                // The shared expert gate is zero, hence sigmoid(0) = 0.5.
                // Each selected expert computes SiLU(x) * x, and its output is
                // combined with the same gated shared-expert contribution.
                float expected = (float) (1.0 / (1.0 + Math.exp(-1.0)));
                assertTrue(values[0] > expected);
                assertTrue(values[3] > expected);
                assertTrue(Math.abs(values[1]) < 1.0e-5f);
                assertTrue(Math.abs(values[2]) < 1.0e-5f);
            }
        }
    }

    private static Map<String, Tensor> parameters(CpuBackend backend) {
        String prefix = "model.layers.0.mlp.";
        Map<String, Tensor> result = new LinkedHashMap<>();
        result.put(prefix + "gate.weight",
                TensorFactory.of(new float[]{2, 0, 0, 2}, backend, 2, 2));
        // Each expert stores [gate; up], with identity matrices for both.
        result.put(prefix + "experts.gate_up_proj",
                TensorFactory.of(new float[]{
                        1, 0, 0, 1, 1, 0, 0, 1,
                        1, 0, 0, 1, 1, 0, 0, 1
                }, backend, 2, 4, 2));
        result.put(prefix + "experts.down_proj",
                TensorFactory.of(new float[]{
                        1, 0, 0, 1,
                        1, 0, 0, 1
                }, backend, 2, 2, 2));
        result.put(prefix + "shared_expert.gate_proj.weight",
                TensorFactory.of(new float[]{1, 0, 0, 1}, backend, 2, 2));
        result.put(prefix + "shared_expert.up_proj.weight",
                TensorFactory.of(new float[]{1, 0, 0, 1}, backend, 2, 2));
        result.put(prefix + "shared_expert.down_proj.weight",
                TensorFactory.of(new float[]{1, 0, 0, 1}, backend, 2, 2));
        result.put(prefix + "shared_expert_gate.weight", TensorFactory.zeros(backend, 1, 2));
        return result;
    }

    private static Qwen3OmniMoeConfig.TalkerConfig talkerConfig() {
        Qwen3OmniMoeConfig.TextConfig text = new Qwen3OmniMoeConfig.TextConfig(
                2, 2, 2, 2, 1, 1, 1, 2,
                2, 1, 8, 16, 1.0e-6, 1_000_000.0);
        Qwen3OmniMoeConfig.CodePredictorConfig predictor =
                new Qwen3OmniMoeConfig.CodePredictorConfig(2, 2, 1, 1, 1, 2, 2, 8);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 2, 2, 1, 1, 1);
    }
}
