package tech.kayys.aljabr.autograd.nn;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.Parameter;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.optim.SGD;

/**
 * End-to-end CPU acceptance test for registered parameters, reverse-mode
 * gradients and the public optimizer API across a small two-layer network.
 */
class RegisteredMlpOptimizerTrainingTest {

    @Test
    void registeredMlpTrainsThroughPublicSgdApiAcrossRepeatedGraphLifecycles() {
        try (CpuBackend backend = new CpuBackend();
             Linear hidden = new Linear(backend, 1, 2, true);
             Linear output = new Linear(backend, 2, 1, true)) {

            // Start from deterministic, non-saturated parameters.
            hidden.namedParameterObjects().get("weight").updateTensor(
                    TensorFactory.of(new float[] { 0.8f, 0.6f }, backend, 2, 1));
            hidden.namedParameterObjects().get("bias").updateTensor(
                    TensorFactory.of(new float[] { 0.2f, 0.1f }, backend, 2));
            output.namedParameterObjects().get("weight").updateTensor(
                    TensorFactory.of(new float[] { 0.5f, 0.4f }, backend, 1, 2));
            output.namedParameterObjects().get("bias").updateTensor(
                    TensorFactory.zeros(backend, 1));

            Map<String, Parameter> parameters = new LinkedHashMap<>();
            hidden.namedParameterObjects().forEach((name, parameter) ->
                    parameters.put("hidden." + name, parameter));
            output.namedParameterObjects().forEach((name, parameter) ->
                    parameters.put("output." + name, parameter));

            Tensor inputValue = TensorFactory.of(new float[] { 1.0f }, backend, 1, 1);
            Tensor targetValue = TensorFactory.of(new float[] { 0.25f }, backend, 1, 1);
            SGD optimizer = new SGD(0.05f);
            float initialLoss;
            try {
                initialLoss = evaluateLoss(hidden, output, inputValue, targetValue);

                for (int step = 0; step < 40; step++) {
                    final int currentStep = step;
                    try (AutogradContext context = new AutogradContext()) {
                        Variable input = context.variable(inputValue, false);
                        Variable target = context.variable(targetValue, false);

                        Variable hiddenActivation = new DifferentiableLinear(hidden, context)
                                .forward(input)
                                .relu();
                        Variable prediction = new DifferentiableLinear(output, context)
                                .forward(hiddenActivation);
                        Variable error = prediction.sub(target);
                        Variable loss = error.mul(error).mean();

                        assertThat(loss.value().item()).isFinite();
                        loss.backward();

                        Map<String, Tensor> gradients = new LinkedHashMap<>();
                        parameters.forEach((name, parameter) -> {
                            Tensor gradient = parameter.tensor().grad();
                            assertThat(gradient)
                                    .as("gradient for %s at step %s", name, currentStep)
                                    .isNotNull();
                            parameter.validateGradient(gradient);
                            for (float value : gradient.toFloatArray()) {
                                assertThat(value).isFinite();
                            }
                            gradients.put(name, gradient);
                        });

                        optimizer.step(parameters, gradients);
                    }
                }

                float finalLoss = evaluateLoss(hidden, output, inputValue, targetValue);
                assertThat(finalLoss)
                        .as("registered-parameter MLP should reduce loss")
                        .isLessThan(initialLoss * 0.1f);

                parameters.forEach((name, parameter) -> {
                    assertThat(parameter.tensor())
                            .as("module registration for %s remains current", name)
                            .isSameAs(name.startsWith("hidden.")
                                    ? hidden.parameters().get(name.substring("hidden.".length()))
                                    : output.parameters().get(name.substring("output.".length())));
                    for (float value : parameter.tensor().toFloatArray()) {
                        assertThat(value).as("parameter %s remains finite", name).isFinite();
                    }
                });
            } finally {
                inputValue.release();
                targetValue.release();
            }
        }
    }

    private static float evaluateLoss(
            Linear hidden,
            Linear output,
            Tensor inputValue,
            Tensor targetValue) {
        try (AutogradContext context = new AutogradContext()) {
            Variable input = context.variable(inputValue, false);
            Variable target = context.variable(targetValue, false);
            Variable hiddenActivation = new DifferentiableLinear(hidden, context)
                    .forward(input)
                    .relu();
            Variable prediction = new DifferentiableLinear(output, context)
                    .forward(hiddenActivation);
            Variable error = prediction.sub(target);
            return error.mul(error).mean().value().item();
        }
    }
}
