package tech.kayys.aljabr.optim;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import tech.kayys.aljabr.core.nn.Parameter;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.autograd.AutogradContext;

/** Stateless stochastic gradient descent. */
public final class SGD implements Optimizer {
    private final float learningRate;

    public SGD(float learningRate) {
        if (!Float.isFinite(learningRate) || learningRate < 0.0f) {
            throw new IllegalArgumentException("Learning rate must be finite and non-negative");
        }
        this.learningRate = learningRate;
    }

    public float learningRate() {
        return learningRate;
    }

    @Override
    public void step(Map<String, Parameter> parameters, Map<String, Tensor> gradients) {
        Objects.requireNonNull(parameters, "parameters must not be null");
        Objects.requireNonNull(gradients, "gradients must not be null");

        Set<Parameter> seenParameters = Collections.newSetFromMap(new IdentityHashMap<>());
        for (Map.Entry<String, Parameter> entry : parameters.entrySet()) {
            String name = Objects.requireNonNull(entry.getKey(), "parameter name must not be null");
            Parameter parameter = Objects.requireNonNull(entry.getValue(), "parameter " + name);
            if (!seenParameters.add(parameter)) {
                throw new IllegalArgumentException(
                        "The same parameter handle is registered under multiple names: " + name);
            }
            Tensor gradient = gradients.get(name);
            if (gradient != null && parameter.isTrainable()) {
                parameter.validateGradient(gradient);
            }
        }

        Map<String, Tensor> updates = new LinkedHashMap<>();
        try (AutogradContext.Scope ignored = AutogradContext.pauseRecording()) {
            try {
                for (Map.Entry<String, Parameter> entry : parameters.entrySet()) {
                    String name = entry.getKey();
                    Parameter parameter = entry.getValue();
                    Tensor gradient = gradients.get(name);
                    if (gradient == null || !parameter.isTrainable()) {
                        continue;
                    }
                    Tensor scaledGradient = gradient.mul(learningRate);
                    try {
                        updates.put(name, parameter.tensor().sub(scaledGradient));
                    } finally {
                        scaledGradient.release();
                    }
                }

                // Validate and publish the complete update set together. If an owner
                // rejects a replacement, Parameter restores earlier publications.
                Map<Parameter, Tensor> parameterUpdates = new LinkedHashMap<>();
                updates.forEach((name, value) -> parameterUpdates.put(parameters.get(name), value));
                Parameter.updateAll(parameterUpdates);
            } catch (RuntimeException | Error failure) {
                java.util.List<Tensor> cleanup = new ArrayList<>();
                updates.forEach((name, value) -> {
                    if (parameters.get(name).tensor() != value) cleanup.add(value);
                });
                OptimizerState.releaseAll(cleanup, failure);
                throw failure;
            }
        }
    }

    @Override
    public void reset() {
        // SGD has no per-parameter state.
    }
}
