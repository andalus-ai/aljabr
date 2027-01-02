package tech.kayys.aljabr.core.nn;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Consumer;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Model-level handle for a tensor registered as a neural-network parameter.
 *
 * <p>The parameter does not own separate storage: it delegates gradient
 * semantics to its tensor and exposes the same live tensor instance used by
 * module execution. The module controls tensor replacement when parameters
 * are moved between devices.</p>
 */
public final class Parameter {

    private static final Object PUBLICATION_LOCK = new Object();

    private final String name;
    private volatile Tensor tensor;
    private final Consumer<Tensor> updateListener;

    Parameter(String name, Tensor tensor, Consumer<Tensor> updateListener) {
        this.name = Objects.requireNonNull(name, "name must not be null");
        this.tensor = Objects.requireNonNull(tensor, "tensor must not be null");
        this.updateListener = Objects.requireNonNull(updateListener, "updateListener must not be null");
    }

    /** Local registration name within the owning module. */
    public String name() {
        return name;
    }

    /** Returns the live tensor backing this parameter. */
    public Tensor tensor() {
        return tensor;
    }

    /** Whether autograd should track operations involving this parameter. */
    public boolean requiresGrad() {
        return tensor.requiresGrad();
    }

    /** Enables or disables gradient tracking on the underlying tensor. */
    public void setRequiresGrad(boolean requiresGrad) {
        tensor.setRequiresGrad(requiresGrad);
    }

    /** Convenience predicate for optimizer parameter filtering. */
    public boolean isTrainable() {
        return requiresGrad();
    }

    /**
     * Replaces this parameter's value while preserving its registration and
     * trainability state.
     *
     * <p>The replacement must retain the parameter's shape, dtype, backend,
     * and device. This is intended for optimizers that produce a new tensor
     * value because tensor arithmetic is immutable.</p>
     *
     * <p>The previous tensor is not released: callers may still hold references
     * to it (for example, from an in-flight forward pass). Resource ownership
     * remains with the module/runtime lifecycle.</p>
     *
     * @param replacement updated tensor value
     */
    public void updateTensor(Tensor replacement) {
        updateAll(Map.of(this, Objects.requireNonNull(replacement, "replacement must not be null")));
    }

    /**
     * Publishes a group of parameter replacements as one failure-atomic operation.
     *
     * <p>All replacements are validated before any owner is notified. If an owner
     * rejects a later replacement, already-published parameters are restored in
     * reverse order. Rollback failures are attached to the original publication
     * failure. The lock also serializes single-parameter and grouped publications
     * across optimizer instances; it does not lock model reads or tensor mutation.</p>
     *
     * @param replacements parameter handles and their staged replacement tensors
     */
    public static void updateAll(Map<Parameter, Tensor> replacements) {
        Objects.requireNonNull(replacements, "replacements must not be null");
        Map<Parameter, Tensor> stagedReplacements = new LinkedHashMap<>(replacements);
        synchronized (PUBLICATION_LOCK) {
            Map<Parameter, Tensor> previousValues = new LinkedHashMap<>();
            for (Map.Entry<Parameter, Tensor> entry : stagedReplacements.entrySet()) {
                Parameter parameter = Objects.requireNonNull(entry.getKey(), "parameter must not be null");
                Tensor replacement = Objects.requireNonNull(entry.getValue(), "replacement must not be null");
                Tensor current = parameter.tensor;
                validateCompatibleValue(current, replacement, "replacement");
                previousValues.put(parameter, current);
            }

            // Allocate rollback bookkeeping before the first owner is changed.
            List<Parameter> orderedParameters = new ArrayList<>(stagedReplacements.keySet());
            int publishedCount = 0;
            try {
                for (Parameter parameter : orderedParameters) {
                    Tensor replacement = stagedReplacements.get(parameter);
                    Tensor current = previousValues.get(parameter);
                    boolean replacementRequiresGrad = replacement.requiresGrad();
                    try {
                        replacement.setRequiresGrad(current.requiresGrad());
                        parameter.updateListener.accept(replacement);
                    } catch (RuntimeException | Error failure) {
                        restoreRejectedReplacement(parameter, current, replacement,
                                replacementRequiresGrad, failure);
                        throw failure;
                    }
                    parameter.tensor = replacement;
                    publishedCount++;
                }
            } catch (RuntimeException | Error failure) {
                for (int index = publishedCount - 1; index >= 0; index--) {
                    Parameter parameter = orderedParameters.get(index);
                    Tensor previous = previousValues.get(parameter);
                    try {
                        parameter.updateListener.accept(previous);
                        parameter.tensor = previous;
                    } catch (RuntimeException | Error rollbackFailure) {
                        if (rollbackFailure != failure) {
                            failure.addSuppressed(rollbackFailure);
                        }
                    }
                }
                throw failure;
            }
        }
    }
    private static void restoreRejectedReplacement(
            Parameter parameter, Tensor current, Tensor replacement,
            boolean originalRequiresGrad, Throwable failure) {
        try {
            parameter.updateListener.accept(current);
        } catch (RuntimeException | Error rollbackFailure) {
            if (rollbackFailure != failure) {
                failure.addSuppressed(rollbackFailure);
            }
        }
        try {
            replacement.setRequiresGrad(originalRequiresGrad);
        } catch (RuntimeException | Error restoreFailure) {
            if (restoreFailure != failure) {
                failure.addSuppressed(restoreFailure);
            }
        }
    }

    /** Validates that a gradient is compatible with this parameter. */
    public void validateGradient(Tensor gradient) {
        Objects.requireNonNull(gradient, "gradient must not be null");
        validateCompatibleValue(tensor, gradient, "gradient");
    }

    private static void validateCompatibleValue(Tensor parameter, Tensor value, String role) {
        if (!java.util.Arrays.equals(parameter.shape().dims(), value.shape().dims())) {
            throw new IllegalArgumentException("Parameter " + role + " shape mismatch: expected "
                    + parameter.shape() + " but got " + value.shape());
        }
        if (parameter.dtype() != value.dtype()) {
            throw new IllegalArgumentException("Parameter " + role + " dtype mismatch: expected "
                    + parameter.dtype() + " but got " + value.dtype());
        }
        if (parameter.backend() != value.backend()) {
            throw new IllegalArgumentException("Parameter " + role + " must use the same compute backend");
        }
        if (parameter.device() != value.device()) {
            throw new IllegalArgumentException("Parameter " + role + " must use the same device");
        }
    }

    void replaceTensor(Tensor replacement) {
        this.tensor = Objects.requireNonNull(replacement, "replacement must not be null");
    }
}
