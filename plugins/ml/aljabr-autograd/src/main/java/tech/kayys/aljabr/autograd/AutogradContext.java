package tech.kayys.aljabr.autograd;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Optional, thread-confined scope for composing differentiable Tensor operations.
 *
 * <p>This class is a lifecycle and ergonomics facade over the canonical
 * reverse-mode engine in {@code aljabr-tensor}. It does not maintain a second
 * graph or implement gradient rules. Tensor operations record their graph
 * nodes, and {@link Variable#backward()} delegates to {@link Tensor#backward()}.</p>
 *
 * <p>Leaf tensors are borrowed. Intermediate tensors created through this
 * context are owned by the context and released by {@link #close()}.
 * Gradients are owned by their leaf tensors and remain borrowed through
 * {@link Variable#grad()}.</p>
 */
public final class AutogradContext implements AutoCloseable {
    private final Thread ownerThread = Thread.currentThread();
    private final List<Tensor> ownedTensors = new ArrayList<>();
    private final Map<Tensor, Boolean> originalRequiresGrad = new IdentityHashMap<>();
    private final Map<Tensor, Boolean> ownedTensorIdentities = new IdentityHashMap<>();
    private boolean backwardCompleted;
    private boolean closed;

    public Variable variable(Tensor value, boolean requiresGrad) {
        ensureOpen();
        Objects.requireNonNull(value, "value must not be null");
        if (value.backend() == null) throw new IllegalArgumentException("Autograd requires a tensor with an explicit backend");
        if (value.dtype() != DType.F32) throw new IllegalArgumentException("The current Tensor autograd contract supports F32 tensors only");
        if (originalRequiresGrad.containsKey(value)) {
            if (value.requiresGrad() != requiresGrad) {
                throw new IllegalArgumentException(
                        "Tensor is already registered in this autograd context with requiresGrad="
                                + value.requiresGrad() + "; cannot re-register with requiresGrad=" + requiresGrad);
            }
            return new Variable(this, value);
        }
        originalRequiresGrad.put(value, value.requiresGrad());
        value.setRequiresGrad(requiresGrad);
        return new Variable(this, value);
    }

    public Variable variable(Tensor value) { return variable(value, true); }

    /**
     * Adopts a newly created non-differentiable tensor (such as a causal or
     * padding mask) into this context so it is released on {@link #close()}.
     */
    public Variable constant(Tensor value) {
        ensureOpen();
        Objects.requireNonNull(value, "value must not be null");
        if (value.backend() == null) throw new IllegalArgumentException("Autograd requires a tensor with an explicit backend");
        if (value.dtype() != DType.F32) throw new IllegalArgumentException("The current Tensor autograd contract supports F32 tensors only");
        if (originalRequiresGrad.containsKey(value)) {
            throw new IllegalArgumentException("A borrowed leaf tensor cannot be adopted as a context-owned constant");
        }
        value.setRequiresGrad(false);
        return result(value);
    }

    Tensor own(Tensor tensor) {
        ensureOpen();
        Objects.requireNonNull(tensor, "owned tensor must not be null");
        if (originalRequiresGrad.containsKey(tensor)) throw new IllegalArgumentException("A borrowed leaf tensor cannot be adopted as an intermediate");
        if (ownedTensorIdentities.containsKey(tensor)) {
            throw new IllegalArgumentException("Tensor is already owned by this autograd context");
        }
        ownedTensorIdentities.put(tensor, Boolean.TRUE);
        ownedTensors.add(tensor);
        return tensor;
    }

    Variable result(Tensor tensor) { return new Variable(this, own(tensor)); }

    Tensor gradientOf(Variable variable) {
        ensureOpen();
        return variable.value().grad();
    }

    void backward(Variable output) {
        validateOutput(output);
        if (!output.requiresGrad()) return;
        if (output.value().numel() != 1) throw new IllegalArgumentException("Implicit backward requires a scalar output; use backward(Tensor outputGradient) for non-scalar outputs");
        output.value().backward();
        backwardCompleted = true;
    }

    void backward(Variable output, Tensor outputGradient) {
        validateOutput(output);
        Objects.requireNonNull(outputGradient, "outputGradient must not be null");
        if (!output.requiresGrad()) return;
        if (outputGradient.backend() != output.value().backend()) throw new IllegalArgumentException("Output gradient must use the same backend instance as the output");
        if (outputGradient.dtype() != DType.F32) throw new IllegalArgumentException("The current Tensor autograd contract supports F32 output gradients only");
        if (!java.util.Arrays.equals(outputGradient.shape().dims(), output.value().shape().dims())) throw new IllegalArgumentException("Output gradient shape mismatch: expected " + output.value().shape() + " but got " + outputGradient.shape());
        output.value().backward(outputGradient);
        backwardCompleted = true;
    }

    private void validateOutput(Variable output) {
        ensureOpen();
        Objects.requireNonNull(output, "output must not be null");
        if (output.context() != this) throw new IllegalArgumentException("Output belongs to a different autograd context");
        if (backwardCompleted) throw new IllegalStateException("This autograd context has already run backward");
    }

    private void ensureOwnerThread() {
        if (Thread.currentThread() != ownerThread) {
            throw new IllegalStateException("Autograd context is confined to its creating thread");
        }
    }

    void ensureOpen() {
        ensureOwnerThread();
        if (closed) throw new IllegalStateException("Autograd context has been closed");
    }

    @Override
    public void close() {
        ensureOwnerThread();
        if (closed) return;
        closed = true;
        Throwable failure = null;
        for (int i = ownedTensors.size() - 1; i >= 0; i--) {
            try { ownedTensors.get(i).release(); }
            catch (RuntimeException | Error cleanupFailure) {
                if (failure == null) failure = cleanupFailure; else failure.addSuppressed(cleanupFailure);
            }
        }
        ownedTensors.clear();
        ownedTensorIdentities.clear();
        for (Map.Entry<Tensor, Boolean> entry : originalRequiresGrad.entrySet()) {
            try { entry.getKey().setRequiresGrad(entry.getValue()); }
            catch (RuntimeException | Error restoreFailure) {
                if (failure == null) failure = restoreFailure; else failure.addSuppressed(restoreFailure);
            }
        }
        originalRequiresGrad.clear();
        if (failure instanceof RuntimeException runtimeFailure) throw runtimeFailure;
        if (failure instanceof Error errorFailure) throw errorFailure;
    }
}
