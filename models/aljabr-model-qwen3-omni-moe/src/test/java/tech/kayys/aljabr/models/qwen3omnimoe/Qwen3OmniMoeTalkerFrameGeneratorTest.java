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

class Qwen3OmniMoeTalkerFrameGeneratorTest {

    @Test
    void samplesFirstCodeThenDelegatesResidualGroups() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeCodePredictor predictor =
                    new Qwen3OmniMoeCodePredictor(talkerConfig(), predictorParameters(backend));
            try (predictor;
                 Qwen3OmniMoeTalkerCodecHead codecHead =
                         new Qwen3OmniMoeTalkerCodecHead(TensorFactory.zeros(backend, 5, 6));
                 Tensor finalHidden = TensorFactory.zeros(backend, 1, 6)) {
                Qwen3OmniMoeTalkerFrameGenerator generator =
                        new Qwen3OmniMoeTalkerFrameGenerator(
                                codecHead, new Qwen3OmniMoeCodePredictorGenerator(predictor));
                int[] sampledGroups = new int[3];
                int[] codes = generator.generate(finalHidden, (logits, group) -> {
                    sampledGroups[group] = group;
                    assertEquals(1, logits.shape().dim(0));
                    return group == 0 ? 2 : group;
                });

                assertArrayEquals(new int[]{2, 1, 2}, codes);
                assertArrayEquals(new int[]{0, 1, 2}, sampledGroups);
            }
        }
    }

    @Test
    void rejectsLayerZeroSampleOutsideCodecVocabulary() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeCodePredictor predictor =
                    new Qwen3OmniMoeCodePredictor(talkerConfig(), predictorParameters(backend));
            try (predictor;
                 Qwen3OmniMoeTalkerCodecHead codecHead =
                         new Qwen3OmniMoeTalkerCodecHead(TensorFactory.zeros(backend, 5, 6));
                 Tensor finalHidden = TensorFactory.zeros(backend, 1, 6)) {
                Qwen3OmniMoeTalkerFrameGenerator generator =
                        new Qwen3OmniMoeTalkerFrameGenerator(
                                codecHead, new Qwen3OmniMoeCodePredictorGenerator(predictor));
                assertThrows(IllegalArgumentException.class,
                        () -> generator.generate(finalHidden, (logits, group) -> 5));
            }
        }
    }

    private static Map<String, Tensor> predictorParameters(CpuBackend backend) {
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
