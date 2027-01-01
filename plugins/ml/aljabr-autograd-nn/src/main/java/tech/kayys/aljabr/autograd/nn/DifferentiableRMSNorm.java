package tech.kayys.aljabr.autograd.nn;

import java.util.Objects;

import tech.kayys.aljabr.autograd.Variable;

/**
 * Differentiable RMS normalization over the last dimension:
 * {@code y = (x / sqrt(mean(x^2, -1) + eps)) * weight}.
 */
public final class DifferentiableRMSNorm {
    private final Variable weight;
    private final float eps;

    public DifferentiableRMSNorm(Variable weight, float eps) {
        if (!Float.isFinite(eps) || eps <= 0.0f) {
            throw new IllegalArgumentException("eps must be finite and positive");
        }
        this.weight = weight;
        this.eps = eps;
    }

    public Variable forward(Variable input) {
        Objects.requireNonNull(input, "input must not be null");
        int lastDim = input.value().shape().rank() - 1;
        Variable meanSq = input.mul(input).mean(lastDim, true);
        Variable normalized = input.div(meanSq.add(eps).sqrt());
        return weight == null ? normalized : normalized.mul(weight);
    }

    public Variable weight() {
        return weight;
    }

    public float eps() {
        return eps;
    }
}
