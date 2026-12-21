package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeTalkerInputProjectionsTest {
    @Test
    void projectsTextAndMultimodalInputsThroughIndependentResizeMlps() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            try (Qwen3OmniMoeTalkerInputProjections projections =
                         new Qwen3OmniMoeTalkerInputProjections(config(), parameters)) {
                Tensor text = TensorFactory.zeros(backend, 2, 3);
                Tensor multimodal = TensorFactory.zeros(backend, 4, 3);
                try {
                    Tensor projectedText = projections.projectText(text);
                    Tensor projectedMultimodal = projections.projectHidden(multimodal);
                    try {
                        assertEquals(2, projectedText.shape().dim(0));
                        assertEquals(6, projectedText.shape().dim(1));
                        assertEquals(4, projectedMultimodal.shape().dim(0));
                        assertEquals(6, projectedMultimodal.shape().dim(1));
                        assertEquals(backend, projectedText.backend());
                        assertEquals(backend, projectedMultimodal.backend());
                    } finally {
                        projectedText.release();
                        projectedMultimodal.release();
                    }
                } finally {
                    text.release();
                    multimodal.release();
                }
            }
        }
    }

    @Test
    void rejectsWrongInputWidthAndUnsupportedActivation() {
        try (CpuBackend backend = new CpuBackend()) {
            Map<String, Tensor> parameters = parameters(backend);
            try (Qwen3OmniMoeTalkerInputProjections projections =
                         new Qwen3OmniMoeTalkerInputProjections(config(), parameters)) {
                Tensor wrongWidth = TensorFactory.zeros(backend, 1, 4);
                try {
                    assertThrows(IllegalArgumentException.class, () -> projections.projectText(wrongWidth));
                } finally {
                    wrongWidth.release();
                }
            }

            Map<String, Tensor> unsupportedParameters = parameters(backend);
            // The module rejects unsupported activation before taking ownership.
            Qwen3OmniMoeConfig.TalkerConfig unsupported = config("gelu");
            assertThrows(IllegalArgumentException.class,
                    () -> new Qwen3OmniMoeTalkerInputProjections(unsupported, unsupportedParameters));
            unsupportedParameters.values().forEach(Tensor::release);
        }
    }

    private static Map<String, Tensor> parameters(CpuBackend backend) {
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
        return config("silu");
    }

    private static Qwen3OmniMoeConfig.TalkerConfig config(String activation) {
        Qwen3OmniMoeConfig.TextConfig text = new Qwen3OmniMoeConfig.TextConfig(
                6, 4, 2, 3, 1, 2, 1, 2, 2, 1, 16, 32, 1.0e-6, 1_000_000.0, activation);
        Qwen3OmniMoeConfig.CodePredictorConfig predictor =
                new Qwen3OmniMoeConfig.CodePredictorConfig(4, 6, 1, 2, 1, 2, 2, 8);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 2, 3, 1, 1, 1);
    }
}
