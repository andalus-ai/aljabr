package tech.kayys.aljabr.autograd.nn;

import java.util.Objects;

import tech.kayys.aljabr.autograd.Variable;

/**
 * Differentiable loss functions built directly on {@link Variable} operations.
 *
 * <p>Every loss preserves backend-neutral execution and records into the
 * caller's active {@code AutogradContext} with no extra host copies.</p>
 */
public final class AutogradLosses {
    private AutogradLosses() {}

    /** Mean squared error: {@code mean((predicted - target)^2)}. */
    public static Variable mseLoss(Variable predicted, Variable target) {
        Objects.requireNonNull(predicted, "predicted must not be null");
        Objects.requireNonNull(target, "target must not be null");
        Variable diff = predicted.sub(target);
        return diff.mul(diff).mean();
    }

    /** Mean absolute error: {@code mean(|predicted - target|)}. */
    public static Variable maeLoss(Variable predicted, Variable target) {
        Objects.requireNonNull(predicted, "predicted must not be null");
        Objects.requireNonNull(target, "target must not be null");
        return predicted.sub(target).abs().mean();
    }

    /**
     * Numerically stable binary cross-entropy with logits:
     * {@code mean(max(z, 0) - z * y + log(1 + exp(-|z|)))}.
     */
    public static Variable binaryCrossEntropyWithLogits(Variable logits, Variable targets) {
        Objects.requireNonNull(logits, "logits must not be null");
        Objects.requireNonNull(targets, "targets must not be null");
        Variable stableLogExp = logits.abs().mul(-1.0f).exp().add(1.0f).log();
        return logits.relu().sub(logits.mul(targets)).add(stableLogExp).mean();
    }
}
