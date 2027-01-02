package tech.kayys.aljabr.autograd;

import java.util.Objects;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Lightweight convenience wrapper around a Tensor participating in Aljabr's
 * canonical eager reverse-mode graph.
 *
 * <p>All forward operations delegate to Tensor. The tensor module owns graph
 * recording and vector-Jacobian products; this wrapper adds context validation
 * and deterministic intermediate-value cleanup only.</p>
 */
public final class Variable {
    private final AutogradContext context;
    private final Tensor value;

    Variable(AutogradContext context, Tensor value) {
        this.context = Objects.requireNonNull(context, "context must not be null");
        this.value = Objects.requireNonNull(value, "value must not be null");
    }

    public Tensor value() { context.ensureOpen(); return value; }
    public boolean requiresGrad() { context.ensureOpen(); return value.requiresGrad(); }
    public Tensor grad() { return context.gradientOf(this); }
    public void backward() { context.backward(this); }
    public void backward(Tensor outputGradient) { context.backward(this, outputGradient); }

    public Variable add(Variable other) { return binary(other, Tensor::add); }
    public Variable addBias(Variable bias) { return add(bias); }
    public Variable sub(Variable other) { return binary(other, Tensor::sub); }
    public Variable mul(Variable other) { return binary(other, Tensor::mul); }
    public Variable div(Variable other) { return binary(other, Tensor::div); }

    public Variable add(float scalar) { context.ensureOpen(); return context.result(value.add(scalar)); }
    public Variable mul(float scalar) { context.ensureOpen(); return context.result(value.mul(scalar)); }
    public Variable div(float scalar) {
        context.ensureOpen();
        if (scalar == 0.0f) throw new IllegalArgumentException("Scalar divisor must not be zero");
        return context.result(value.div(scalar));
    }
    public Variable matmul(Variable other) { return binary(other, Tensor::matmul); }
    public Variable transpose(int dim0, int dim1) { context.ensureOpen(); return context.result(value.transpose(dim0, dim1)); }
    public Variable reshape(long... newShape) { context.ensureOpen(); return context.result(value.reshape(newShape)); }
    public AutogradContext autogradContext() { return context; }
    public Variable sum() { context.ensureOpen(); return context.result(value.sum()); }
    public Variable sum(int dim, boolean keepDim) { context.ensureOpen(); return context.result(value.sum(dim, keepDim)); }
    public Variable mean() { context.ensureOpen(); return context.result(value.mean()); }
    public Variable mean(int dim, boolean keepDim) { context.ensureOpen(); return context.result(value.mean(dim, keepDim)); }
    public Variable max() { context.ensureOpen(); return context.result(value.max()); }

    public Variable relu() { context.ensureOpen(); return context.result(value.relu()); }
    public Variable softplus() { context.ensureOpen(); return context.result(value.softplus()); }
    public Variable silu() { context.ensureOpen(); return context.result(value.silu()); }
    public Variable gelu() { context.ensureOpen(); return context.result(value.gelu()); }
    public Variable sigmoid() { context.ensureOpen(); return context.result(value.sigmoid()); }
    public Variable tanh() { context.ensureOpen(); return context.result(value.tanh()); }
    public Variable exp() { context.ensureOpen(); return context.result(value.exp()); }
    public Variable log() { context.ensureOpen(); return context.result(value.log()); }
    public Variable sqrt() { context.ensureOpen(); return context.result(value.sqrt()); }
    public Variable abs() { context.ensureOpen(); return context.result(value.abs()); }
    public Variable pow(float exponent) { context.ensureOpen(); return context.result(value.pow(exponent)); }
    public Variable indexSelect(int axis, Tensor indices) {
        context.ensureOpen();
        Objects.requireNonNull(indices, "indices must not be null");
        return context.result(value.indexSelect(axis, indices));
    }

    /**
     * Numerically stable differentiable softmax over {@code dim} composed from
     * primitive autograd operations using a detached max shift.
     */
    public Variable softmax(int dim) {
        context.ensureOpen();
        Variable shifted = detachedMaxShift(dim);
        Variable expValues = shifted.exp();
        return expValues.div(expValues.sum(dim, true));
    }

    /**
     * Numerically stable differentiable log-softmax over {@code dim} composed from
     * primitive autograd operations using a detached max shift:
     * {@code (x - max(x)) - log(sum(exp(x - max(x))))}.
     */
    public Variable logSoftmax(int dim) {
        context.ensureOpen();
        Variable shifted = detachedMaxShift(dim);
        Variable logSumExp = shifted.exp().sum(dim, true).log();
        return shifted.sub(logSumExp);
    }

    private Variable detachedMaxShift(int dim) {
        Tensor detachedMax;
        Tensor maxValues = value.max(dim, true);
        try {
            detachedMax = tech.kayys.aljabr.core.tensor.TensorFactory.of(
                    maxValues.toFloatArray(), value.backend(), maxValues.shape().dims());
        } finally {
            maxValues.release();
        }
        context.own(detachedMax);
        detachedMax.setRequiresGrad(false);
        return this.sub(new Variable(context, detachedMax));
    }

    private Variable binary(Variable other, TensorBinary operation) {
        requireCompatibleContext(other);
        return context.result(operation.apply(value, other.value));
    }

    private void requireCompatibleContext(Variable other) {
        context.ensureOpen();
        Objects.requireNonNull(other, "other must not be null");
        other.context.ensureOpen();
        if (other.context != context) throw new IllegalArgumentException("Variables must belong to the same autograd context");
        if (value.backend() != other.value.backend()) throw new IllegalArgumentException("Variables must use the same compute backend instance");
    }

    AutogradContext context() { return context; }
    @FunctionalInterface private interface TensorBinary { Tensor apply(Tensor left, Tensor right); }
}
