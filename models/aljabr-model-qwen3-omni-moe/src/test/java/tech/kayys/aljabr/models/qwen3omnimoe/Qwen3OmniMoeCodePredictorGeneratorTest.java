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

class Qwen3OmniMoeCodePredictorGeneratorTest {

    @Test
    void rePrefillsGrowingSequenceAndGeneratesEveryResidualCodebook() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeCodePredictor predictor =
                    new Qwen3OmniMoeCodePredictor(talkerConfig(), parameters(backend));
            try (predictor;
                 Tensor layer0Embedding = TensorFactory.zeros(backend, 1, 6);
                 Tensor lastTalkerHidden = TensorFactory.zeros(backend, 1, 6)) {
                int[] sampledGroups = new int[2];
                CodePredictorSampler sampler = (logits, codeGroup) -> {
                    assertArrayEquals(new long[]{1, 5}, logits.shape().dims());
                    sampledGroups[codeGroup - 1] = codeGroup;
                    return codeGroup;
                };

                int[] codes = new Qwen3OmniMoeCodePredictorGenerator(predictor)
                        .generate(2, layer0Embedding, lastTalkerHidden, sampler);

                assertArrayEquals(new int[]{2, 1, 2}, codes);
                assertArrayEquals(new int[]{1, 2}, sampledGroups);
            }
        }
    }

    @Test
    void acceptsTypedTalkerFrameOutputAndKeepsItsTensorsBorrowed() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeCodePredictor predictor =
                    new Qwen3OmniMoeCodePredictor(talkerConfig(), parameters(backend));
            try (predictor;
                 Tensor layer0Embedding = TensorFactory.zeros(backend, 1, 6);
                 Tensor lastTalkerHidden = TensorFactory.zeros(backend, 1, 6)) {
                Qwen3OmniMoeTalkerFrameOutput frame =
                        new Qwen3OmniMoeTalkerFrameOutput(2, layer0Embedding, lastTalkerHidden);

                int[] codes = new Qwen3OmniMoeCodePredictorGenerator(predictor)
                        .generate(frame, (logits, group) -> group);

                assertArrayEquals(new int[]{2, 1, 2}, codes);
                assertEquals(6, frame.finalHiddenState().shape().dim(1));
                assertEquals(6, frame.layer0Embedding().shape().dim(1));
            }
        }
    }

    @Test
    void typedTalkerFrameRejectsLayer0CodeOutsidePredictorVocabulary() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeCodePredictor predictor =
                    new Qwen3OmniMoeCodePredictor(talkerConfig(), parameters(backend));
            try (predictor;
                 Tensor layer0Embedding = TensorFactory.zeros(backend, 1, 6);
                 Tensor lastTalkerHidden = TensorFactory.zeros(backend, 1, 6)) {
                Qwen3OmniMoeTalkerFrameOutput frame =
                        new Qwen3OmniMoeTalkerFrameOutput(5, layer0Embedding, lastTalkerHidden);

                assertThrows(IllegalArgumentException.class,
                        () -> new Qwen3OmniMoeCodePredictorGenerator(predictor)
                                .generate(frame, (logits, group) -> group));
            }
        }
    }

    @Test
    void typedTalkerFrameRejectsTensorsFromDifferentBackends() {
        try (CpuBackend firstBackend = new CpuBackend();
             CpuBackend secondBackend = new CpuBackend();
             Tensor layer0Embedding = TensorFactory.zeros(firstBackend, 1, 6);
             Tensor lastTalkerHidden = TensorFactory.zeros(secondBackend, 1, 6)) {
            assertThrows(IllegalArgumentException.class,
                    () -> new Qwen3OmniMoeTalkerFrameOutput(
                            0, layer0Embedding, lastTalkerHidden));
        }
    }

    @Test
    void talkerFrameOutputRejectsMismatchedFrameShapes() {
        try (CpuBackend backend = new CpuBackend();
             Tensor layer0Embedding = TensorFactory.zeros(backend, 2, 6);
             Tensor lastTalkerHidden = TensorFactory.zeros(backend, 1, 6)) {
            assertThrows(IllegalArgumentException.class,
                    () -> new Qwen3OmniMoeTalkerFrameOutput(
                            0, layer0Embedding, lastTalkerHidden));
        }
    }

    @Test
    void rejectsSamplerTokenOutsideCodecVocabulary() {
        try (CpuBackend backend = new CpuBackend()) {
            Qwen3OmniMoeCodePredictor predictor =
                    new Qwen3OmniMoeCodePredictor(talkerConfig(), parameters(backend));
            try (predictor;
                 Tensor layer0Embedding = TensorFactory.zeros(backend, 1, 6);
                 Tensor lastTalkerHidden = TensorFactory.zeros(backend, 1, 6)) {
                assertThrows(IllegalArgumentException.class,
                        () -> new Qwen3OmniMoeCodePredictorGenerator(predictor)
                                .generate(0, layer0Embedding, lastTalkerHidden,
                                        (logits, group) -> 5));
            }
        }
    }

    @Test
    void greedySamplerSelectsFirstMaximumAndRejectsNonFiniteLogits() {
        try (CpuBackend backend = new CpuBackend();
             Tensor logits = TensorFactory.of(new float[]{-1, 3, 3, 2}, backend, 1, 4);
             Tensor invalid = TensorFactory.of(
                     new float[]{0, Float.NaN, 1}, backend, 1, 3)) {
            GreedyCodePredictorSampler sampler = new GreedyCodePredictorSampler();
            assertEquals(1, sampler.sample(logits, 1));
            assertThrows(IllegalStateException.class, () -> sampler.sample(invalid, 2));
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
