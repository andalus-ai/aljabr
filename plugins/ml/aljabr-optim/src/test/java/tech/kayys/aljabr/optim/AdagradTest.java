package tech.kayys.aljabr.optim;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.data.Offset.offset;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Map;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.Parameter;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class AdagradTest {

    @Test
    void validatesHyperparameters() {
        assertThrows(IllegalArgumentException.class, () -> new Adagrad(-0.1f, 1.0e-8f));
        assertThrows(IllegalArgumentException.class, () -> new Adagrad(Float.NaN, 1.0e-8f));
        assertThrows(IllegalArgumentException.class, () -> new Adagrad(0.1f, 0.0f));
        assertThrows(IllegalArgumentException.class, () -> new Adagrad(0.1f, Float.NaN));
        assertThrows(IllegalArgumentException.class, () -> new Adagrad(0.1f, Float.POSITIVE_INFINITY));
    }

    @Test
    void matchesIndependentTwoStepScalarReference() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor initial = TensorFactory.of(new float[] { 2.0f }, backend, 1, 1);
            Tensor firstGradient = TensorFactory.of(new float[] { 0.5f }, backend, 1, 1);
            Tensor secondGradient = TensorFactory.of(new float[] { -0.25f }, backend, 1, 1);
            try (Linear layer = new Linear(initial, null);
                 Adagrad optimizer = new Adagrad(0.1f, 0.01f)) {
                Parameter parameter = layer.namedParameterObjects().get("weight");
                try {
                    double accumulated1 = 0.5 * 0.5;
                    double expected1 = 2.0 - 0.1 * 0.5 / (Math.sqrt(accumulated1) + 0.01);
                    optimizer.step(Map.of("weight", parameter), Map.of("weight", firstGradient));
                    assertThat(parameter.tensor().toFloatArray()[0]).isCloseTo((float) expected1, offset(1.0e-6f));

                    double accumulated2 = accumulated1 + 0.25 * 0.25;
                    double expected2 = expected1 - 0.1 * -0.25 / (Math.sqrt(accumulated2) + 0.01);
                    optimizer.step(Map.of("weight", parameter), Map.of("weight", secondGradient));
                    assertThat(parameter.tensor().toFloatArray()[0]).isCloseTo((float) expected2, offset(1.0e-6f));
                } finally {
                    firstGradient.release();
                    secondGradient.release();
                }
            }
        }
    }

    @Test
    void parameterReplacementStartsWithFreshAccumulator() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor initial = TensorFactory.of(new float[] { 1.0f }, backend, 1, 1);
            Tensor replacement = TensorFactory.of(new float[] { 2.0f }, backend, 1, 1);
            Tensor gradient = TensorFactory.of(new float[] { 0.5f }, backend, 1, 1);
            try (Linear layer = new Linear(initial, null);
                 Adagrad optimizer = new Adagrad(0.1f, 0.01f)) {
                Parameter parameter = layer.namedParameterObjects().get("weight");
                try {
                    optimizer.step(Map.of("weight", parameter), Map.of("weight", gradient));
                    parameter.updateTensor(replacement);
                    optimizer.step(Map.of("weight", parameter), Map.of("weight", gradient));

                    double freshAccumulator = 0.5 * 0.5;
                    double expected = 2.0 - 0.1 * 0.5 / (Math.sqrt(freshAccumulator) + 0.01);
                    assertThat(parameter.tensor().toFloatArray()[0]).isCloseTo((float) expected, offset(1.0e-6f));
                } finally {
                    gradient.release();
                }
            }
        }
    }

    @Test
    void validatesAllGradientsBeforeUpdatingAnyParameter() {
        try (CpuBackend backend = new CpuBackend();
             Linear layer = new Linear(backend, 2, 2, true);
             Adagrad optimizer = new Adagrad(0.1f, 1.0e-8f)) {
            Parameter weight = layer.namedParameterObjects().get("weight");
            Parameter bias = layer.namedParameterObjects().get("bias");
            Tensor originalWeight = weight.tensor();
            Tensor validWeightGradient = TensorFactory.ones(backend, 2, 2);
            Tensor invalidBiasGradient = TensorFactory.zeros(backend, 3);
            try {
                assertThrows(IllegalArgumentException.class, () -> optimizer.step(
                        Map.of("weight", weight, "bias", bias),
                        Map.of("weight", validWeightGradient, "bias", invalidBiasGradient)));
                assertThat(weight.tensor()).isSameAs(originalWeight);
            } finally {
                validWeightGradient.release();
                invalidBiasGradient.release();
            }
        }
    }

    @Test
    void missingAndFrozenParametersAreSkipped() {
        try (CpuBackend backend = new CpuBackend();
             Linear layer = new Linear(backend, 2, 2, true);
             Adagrad optimizer = new Adagrad(0.1f, 1.0e-8f)) {
            Parameter weight = layer.namedParameterObjects().get("weight");
            Parameter bias = layer.namedParameterObjects().get("bias");
            bias.setRequiresGrad(false);
            Tensor gradient = TensorFactory.ones(backend, 2, 2);
            try {
                Tensor originalWeight = weight.tensor();
                Tensor originalBias = bias.tensor();
                optimizer.step(Map.of("weight", weight, "bias", bias), Map.of());
                assertThat(weight.tensor()).isSameAs(originalWeight);
                assertThat(bias.tensor()).isSameAs(originalBias);

                optimizer.step(Map.of("weight", weight, "bias", bias), Map.of("weight", gradient));
                assertThat(weight.tensor()).isNotSameAs(originalWeight);
                assertThat(bias.tensor()).isSameAs(originalBias);
            } finally {
                gradient.release();
            }
        }
    }

    @Test
    void resetClearsAccumulatorAndPreservesHyperparameters() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor initial = TensorFactory.of(new float[] { 1.0f }, backend, 1, 1);
            Tensor gradient = TensorFactory.of(new float[] { 0.5f }, backend, 1, 1);
            try (Linear layer = new Linear(initial, null);
                 Adagrad optimizer = new Adagrad(0.1f, 0.01f)) {
                Parameter parameter = layer.namedParameterObjects().get("weight");
                try {
                    optimizer.step(Map.of("weight", parameter), Map.of("weight", gradient));
                    optimizer.reset();
                    optimizer.step(Map.of("weight", parameter), Map.of("weight", gradient));

                    double firstStep = 0.1 * 0.5 / (Math.sqrt(0.5 * 0.5) + 0.01);
                    double freshAccumulator = 0.5 * 0.5;
                    double expected = (1.0 - firstStep) - 0.1 * 0.5 / (Math.sqrt(freshAccumulator) + 0.01);
                    assertThat(parameter.tensor().toFloatArray()[0]).isCloseTo((float) expected, offset(1.0e-6f));
                    assertThat(optimizer.learningRate()).isEqualTo(0.1f);
                    assertThat(optimizer.epsilon()).isEqualTo(0.01f);
                } finally {
                    gradient.release();
                }
            }
        }
    }
}
