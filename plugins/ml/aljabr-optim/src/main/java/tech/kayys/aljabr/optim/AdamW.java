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

/**
 * Adam with decoupled weight decay.
 *
 * <p>Operations on one optimizer instance are serialized because its moment
 * tensors and step counters are mutable owned state. This does not coordinate
 * external parameter access or updates made through another optimizer instance.</p>
 */
public final class AdamW implements Optimizer, AutoCloseable {
    private final float learningRate;
    private final float beta1;
    private final float beta2;
    private final float epsilon;
    private final float weightDecay;
    private final OptimizerState state = new OptimizerState();
    // Guards this instance's mutable moments and tensor ownership transitions.
    // The monitor serializes callers; this flag rejects same-thread reentrant lifecycle calls.
    private boolean operationActive;

    public AdamW(float learningRate, float beta1, float beta2, float epsilon, float weightDecay) {
        if (!Float.isFinite(learningRate) || learningRate < 0.0f) {
            throw new IllegalArgumentException("Learning rate must be finite and non-negative");
        }
        if (!Float.isFinite(beta1) || beta1 < 0.0f || beta1 >= 1.0f) {
            throw new IllegalArgumentException("beta1 must be in [0, 1)");
        }
        if (!Float.isFinite(beta2) || beta2 < 0.0f || beta2 >= 1.0f) {
            throw new IllegalArgumentException("beta2 must be in [0, 1)");
        }
        if (!Float.isFinite(epsilon) || epsilon <= 0.0f) {
            throw new IllegalArgumentException("epsilon must be finite and positive");
        }
        if (!Float.isFinite(weightDecay) || weightDecay < 0.0f) {
            throw new IllegalArgumentException("weight decay must be finite and non-negative");
        }
        this.learningRate = learningRate;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
        this.weightDecay = weightDecay;
    }

    /**
     * Applies one update. Calls on this optimizer instance are serialized because
     * its moment tensors and per-parameter step counters are mutable owned state.
     * Reentrant lifecycle calls from tensor/backend callbacks are rejected.
     */
    @Override
    public synchronized void step(Map<String, Parameter> parameters, Map<String, Tensor> gradients) {
        beginOperation();
        try {
            Objects.requireNonNull(parameters, "parameters must not be null");
            Objects.requireNonNull(gradients, "gradients must not be null");

            boolean hasGradient = false;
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
                    hasGradient = true;
                }
            }
            if (!hasGradient) {
                return;
            }

            try (AutogradContext.Scope ignored = AutogradContext.pauseRecording()) {
                Map<String, Tensor> nextFirst = new LinkedHashMap<>();
                Map<String, Tensor> nextSecond = new LinkedHashMap<>();
                Map<String, Tensor> updates = new LinkedHashMap<>();
                Map<String, Long> nextSteps = new LinkedHashMap<>();
                try {
                    for (Map.Entry<String, Parameter> entry : parameters.entrySet()) {
                        String name = entry.getKey();
                        Parameter parameter = entry.getValue();
                        Tensor gradient = gradients.get(name);
                        if (gradient == null || !parameter.isTrainable()) {
                            continue;
                        }

                        Tensor current = parameter.tensor();
                        boolean parameterReplaced = state.parameterSnapshots.containsKey(name)
                                && state.parameterSnapshots.get(name) != current;
                        long nextStep = parameterReplaced ? 1L : state.parameterSteps.getOrDefault(name, 0L) + 1L;
                        float correction1 = 1.0f - (float) Math.pow(beta1, nextStep);
                        float correction2 = 1.0f - (float) Math.pow(beta2, nextStep);
                        Tensor previousFirst = parameterReplaced ? null : state.firstMoment.get(name);
                        Tensor previousSecond = parameterReplaced ? null : state.secondMoment.get(name);
                        Tensor first = updateFirstMoment(gradient, previousFirst);
                        nextFirst.put(name, first);
                        Tensor second = updateSecondMoment(gradient, previousSecond);
                        nextSecond.put(name, second);
                        Tensor update = computeUpdate(current, first, second, correction1, correction2);
                        updates.put(name, update);
                        nextSteps.put(name, nextStep);
                    }

                    // Publish the complete parameter set as one failure-atomic operation.
                    // Optimizer state remains untouched until every owner accepts the update.
                    Map<Parameter, Tensor> parameterUpdates = new LinkedHashMap<>();
                    updates.forEach((name, value) -> parameterUpdates.put(parameters.get(name), value));
                    Parameter.updateAll(parameterUpdates);

                    // Commit every state map before releasing any retired moment. A release
                    // failure must not leave first/second moments, snapshots, and step counts
                    // describing different optimizer iterations.
                    java.util.List<Tensor> retiredMoments = new ArrayList<>(
                            nextFirst.size() + nextSecond.size());
                    nextFirst.forEach((name, value) -> {
                        Tensor old = state.firstMoment.put(name, value);
                        if (old != null) retiredMoments.add(old);
                    });
                    nextSecond.forEach((name, value) -> {
                        Tensor old = state.secondMoment.put(name, value);
                        if (old != null) retiredMoments.add(old);
                    });
                    updates.forEach((name, value) -> {
                        state.parameterSnapshots.put(name, value);
                        state.parameterSteps.put(name, nextSteps.get(name));
                    });

                    // State and model publication are complete at this point. Cleanup
                    // failures are reported, but cannot roll back or partially commit state.
                    OptimizerState.releaseAll(retiredMoments, null);
                } catch (RuntimeException | Error failure) {
                    // Keep cleanup failures secondary to the computation/publication
                    // failure, and attempt every still-owned staged tensor.
                    java.util.List<Tensor> cleanup = new ArrayList<>();
                    nextFirst.forEach((name, value) -> {
                        if (state.firstMoment.get(name) != value) cleanup.add(value);
                    });
                    nextSecond.forEach((name, value) -> {
                        if (state.secondMoment.get(name) != value) cleanup.add(value);
                    });
                    updates.forEach((name, value) -> {
                        if (parameters.get(name).tensor() != value) cleanup.add(value);
                    });
                    OptimizerState.releaseAll(cleanup, failure);
                    throw failure;
                }
            }
            } finally {
            endOperation();
        }
    }

    private void beginOperation() {
        if (operationActive) {
            throw new IllegalStateException("AdamW lifecycle operations cannot be re-entered");
        }
        operationActive = true;
    }

    private void endOperation() {
        operationActive = false;
    }

    private Tensor updateFirstMoment(Tensor gradient, Tensor previous) {
        try (Tensor base = previous == null ? gradient.zerosLike() : previous.mul(beta1);
             Tensor contribution = gradient.mul(1.0f - beta1)) {
            return base.add(contribution);
        }
    }

    private Tensor updateSecondMoment(Tensor gradient, Tensor previous) {
        try (Tensor base = previous == null ? gradient.zerosLike() : previous.mul(beta2);
             Tensor squared = gradient.mul(gradient);
             Tensor contribution = squared.mul(1.0f - beta2)) {
            return base.add(contribution);
        }
    }

    private Tensor computeUpdate(
            Tensor current, Tensor first, Tensor second, float correction1, float correction2) {
        try (Tensor firstHat = first.div(correction1);
             Tensor secondHat = second.div(correction2);
             Tensor root = secondHat.sqrt();
             Tensor denominator = root.add(epsilon);
             Tensor adaptive = firstHat.div(denominator);
             Tensor decay = current.mul(learningRate * weightDecay);
             Tensor decayed = current.sub(decay);
             Tensor scaledAdaptive = adaptive.mul(learningRate)) {
            return decayed.sub(scaledAdaptive);
        }
    }

    @Override
    public synchronized void reset() {
        beginOperation();
        try {
            state.clear();
        } finally {
            endOperation();
        }
    }

    @Override
    public synchronized void close() {
        reset();
    }
}
