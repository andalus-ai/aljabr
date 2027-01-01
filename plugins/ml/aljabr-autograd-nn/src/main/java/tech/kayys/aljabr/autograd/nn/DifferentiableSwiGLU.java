package tech.kayys.aljabr.autograd.nn;

import java.util.Objects;

import tech.kayys.aljabr.autograd.Variable;

/**
 * Differentiable SwiGLU feed-forward block used in modern transformer
 * architectures:
 * {@code down((silu(x * W_gate^T) * (x * W_up^T)) * W_down^T)}.
 *
 * <p>All projections reuse {@link Variable} operations so gradients flow
 * cleanly through gate, up, and down weights without copying to the host.</p>
 */
public final class DifferentiableSwiGLU {
    private final Variable gateWeight;
    private final Variable upWeight;
    private final Variable downWeight;

    public DifferentiableSwiGLU(Variable gateWeight, Variable upWeight, Variable downWeight) {
        this.gateWeight = Objects.requireNonNull(gateWeight, "gateWeight must not be null");
        this.upWeight = Objects.requireNonNull(upWeight, "upWeight must not be null");
        this.downWeight = Objects.requireNonNull(downWeight, "downWeight must not be null");
    }

    public Variable forward(Variable input) {
        Objects.requireNonNull(input, "input must not be null");
        Variable gate = input.matmul(gateWeight.transpose(0, 1)).silu();
        Variable up = input.matmul(upWeight.transpose(0, 1));
        return gate.mul(up).matmul(downWeight.transpose(0, 1));
    }

    public Variable gateWeight() {
        return gateWeight;
    }

    public Variable upWeight() {
        return upWeight;
    }

    public Variable downWeight() {
        return downWeight;
    }
}
