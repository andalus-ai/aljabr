package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeCodePredictorTest {

    @Test
    void composesEmbeddingsProjectionDecoderNormAndCodebookHeads() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            Qwen3OmniMoeCodePredictor predictor =
                    new Qwen3OmniMoeCodePredictor(talkerConfig(), parameters);
            try (predictor;
                 Tensor talkerHidden = TensorFactory.zeros(backend, 2, 6);
                 Tensor projected = predictor.projectTalkerHidden(talkerHidden);
                 Tensor input = TensorFactory.zeros(backend, 2, 4);
                 Tensor hidden = predictor.forward(input);
                 Tensor logits = predictor.logits(1, hidden)) {
                assertEquals(2, predictor.residualCodebookCount());
                assertEquals(1, predictor.layerCount());
                assertArrayEquals(new long[]{2, 4}, projected.shape().dims());
                assertArrayEquals(new long[]{2, 4}, hidden.shape().dims());
                assertArrayEquals(new long[]{2, 5}, logits.shape().dims());
                for (float value : logits.toFloatArray()) {
                    assertTrue(Float.isFinite(value));
                }
            }
        }
    }

    @Test
    void constructsAndRunsPredictorFromMappedCheckpointTensors() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeConfig.TalkerConfig config = talkerConfig();
            Qwen3OmniMoeCodePredictorCheckpointMapper mapper =
                    new Qwen3OmniMoeCodePredictorCheckpointMapper();
            Map<String, Tensor> checkpoint = new LinkedHashMap<>();
            mapper.expectedTensors(config).forEach((name, spec) -> {
                long[] shape = new long[spec.shape().length];
                int[] dimensions = spec.shape();
                for (int axis = 0; axis < dimensions.length; axis++) {
                    shape[axis] = dimensions[axis];
                }
                checkpoint.put(name, TensorFactory.zeros(backend, shape));
            });

            Map<String, Tensor> parameters = mapper.mapParameters(config, checkpoint);
            Qwen3OmniMoeCodePredictor predictor =
                    new Qwen3OmniMoeCodePredictor(config, parameters);
            try (predictor;
                 Tensor input = TensorFactory.zeros(backend, 2, 4);
                 Tensor hidden = predictor.forward(input);
                 Tensor logits = predictor.logits(0, hidden)) {
                assertEquals(2, predictor.residualCodebookCount());
                assertArrayEquals(new long[]{2, 4}, hidden.shape().dims());
                assertArrayEquals(new long[]{2, 5}, logits.shape().dims());
                for (float value : logits.toFloatArray()) {
                    assertTrue(Float.isFinite(value));
                }
            }
        }
    }

    @Test
    void rejectsInvalidResidualGroupAndCheckpointShape() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            Qwen3OmniMoeCodePredictor predictor =
                    new Qwen3OmniMoeCodePredictor(talkerConfig(), parameters);
            try (predictor; Tensor hidden = TensorFactory.zeros(backend, 1, 4)) {
                assertThrows(IllegalArgumentException.class, () -> predictor.logits(2, hidden));
                assertThrows(IllegalArgumentException.class, () -> predictor.embedResidualCode(-1, hidden));
            }

            parameters = parameters(backend);
            parameters.get("code_predictor.small_to_mtp_projection.weight").release();
            parameters.put("code_predictor.small_to_mtp_projection.weight",
                    TensorFactory.zeros(backend, 4, 5));
            Map<String, Tensor> invalid = parameters;
            assertThrows(IllegalArgumentException.class,
                    () -> new Qwen3OmniMoeCodePredictor(talkerConfig(), invalid));
            invalid.values().forEach(Tensor::release);
        }
    }

    private static Map<String, Tensor> parameters(CpuBackend backend) {
        Map<String, Tensor> result = new LinkedHashMap<>();
        for (int group = 0; group < 2; group++) {
            result.put("code_predictor.model.codec_embedding." + group + ".weight",
                    TensorFactory.zeros(backend, 5, 6));
            result.put("code_predictor.lm_head." + group + ".weight",
                    TensorFactory.zeros(backend, 5, 4));
        }
        result.put("code_predictor.model.norm.weight", TensorFactory.ones(backend, 4));
        result.put("code_predictor.small_to_mtp_projection.weight",
                TensorFactory.zeros(backend, 4, 6));
        result.put("code_predictor.small_to_mtp_projection.bias", TensorFactory.zeros(backend, 4));

        String layer = "code_predictor.model.layers.0.";
        result.put(layer + "input_layernorm.weight", TensorFactory.ones(backend, 4));
        result.put(layer + "self_attn.q_proj.weight", TensorFactory.zeros(backend, 4, 4));
        result.put(layer + "self_attn.k_proj.weight", TensorFactory.zeros(backend, 2, 4));
        result.put(layer + "self_attn.v_proj.weight", TensorFactory.zeros(backend, 2, 4));
        result.put(layer + "self_attn.q_norm.weight", TensorFactory.ones(backend, 2));
        result.put(layer + "self_attn.k_norm.weight", TensorFactory.ones(backend, 2));
        result.put(layer + "self_attn.o_proj.weight", TensorFactory.zeros(backend, 4, 4));
        result.put(layer + "post_attention_layernorm.weight", TensorFactory.ones(backend, 4));
        result.put(layer + "mlp.gate_proj.weight", TensorFactory.zeros(backend, 6, 4));
        result.put(layer + "mlp.up_proj.weight", TensorFactory.zeros(backend, 6, 4));
        result.put(layer + "mlp.down_proj.weight", TensorFactory.zeros(backend, 4, 6));
        return result;
    }

    private static Qwen3OmniMoeConfig.TalkerConfig talkerConfig() {
        Qwen3OmniMoeConfig.TextConfig text = new Qwen3OmniMoeConfig.TextConfig(
                6, 8, 0, 0, 1, 2, 1, 2,
                0, 0, 16, 32, 1.0e-6, 1_000_000.0);
        Qwen3OmniMoeConfig.CodePredictorConfig predictor =
                new Qwen3OmniMoeConfig.CodePredictorConfig(4, 6, 1, 2, 1, 2, 3, 5);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 3, 8, 1, 1, 1);
    }
}
