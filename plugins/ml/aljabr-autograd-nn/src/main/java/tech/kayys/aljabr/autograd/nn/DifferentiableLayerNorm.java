package tech.kayys.aljabr.autograd.nn;

import java.util.Objects;

import tech.kayys.aljabr.autograd.Variable;

/**
 * Differentiable layer normalization over the last dimension:
 * {@code y = ((x - mean(x, -1)) / sqrt(var(x, -1) + eps)) * weight + bias}.
 */
public final class DifferentiableLayerNorm {
    private final Variable weight;
    private final Variable bias;
    private final float eps;

    public DifferentiableLayerNorm(Variable weight, Variable bias, float eps) {
        if (!Float.isFinite(eps) || eps <= 0.0f) {
            throw new IllegalArgumentException("eps must be finite and positive");
        }
        this.weight = weight;
        this.bias = bias;
        this.eps = eps;
    }

    public Variable forward(Variable input) {
        Objects.requireNonNull(input, "input must not be null");
        int lastDim = input.value().shape().rank() - 1;
        Variable centered = input.sub(input.mean(lastDim, true));
        Variable variance = centered.mul(centered).mean(lastDim, true);
        Variable normalized = centered.div(variance.add(eps).sqrt());
        Variable scaled = weight == null ? normalized : normalized.mul(weight);
        return bias == null ? scaled : scaled.addBias(bias);
    }

    public Variable weight() {
        return weight;
    }

    public Variable bias() {
        return bias;
    }

    public float eps() {
        return eps;
    }
}
