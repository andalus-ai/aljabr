package tech.kayys.aljabr.autograd.nn;

import java.util.Arrays;
import java.util.Objects;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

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
     *
     * <p>Requires {@code logits} and {@code targets} to have identical shapes,
     * and every target value to be finite and within {@code [0, 1]}. Note that
     * value validation reads {@code targets} to the host; on device backends
     * where targets are already validated upstream, prefer
     * {@link #binaryCrossEntropyWithLogits(Variable, Variable, boolean)} with
     * {@code validateTargetValues = false} to avoid per-step transfers.</p>
     */
    public static Variable binaryCrossEntropyWithLogits(Variable logits, Variable targets) {
        return binaryCrossEntropyWithLogits(logits, targets, true);
    }

    /**
     * Numerically stable binary cross-entropy with logits with optional host-side
     * target range/finiteness validation. Shape equality is always checked.
     */
    public static Variable binaryCrossEntropyWithLogits(
            Variable logits, Variable targets, boolean validateTargetValues) {
        Objects.requireNonNull(logits, "logits must not be null");
        Objects.requireNonNull(targets, "targets must not be null");
        long[] logitDims = logits.value().shape().dims();
        long[] targetDims = targets.value().shape().dims();
        if (!Arrays.equals(logitDims, targetDims)) {
            throw new IllegalArgumentException(
                    "binaryCrossEntropyWithLogits requires logits and targets to have identical shape; got "
                            + Arrays.toString(logitDims) + " vs " + Arrays.toString(targetDims));
        }
        if (validateTargetValues) {
            float[] targetValues = targets.value().toFloatArray();
            for (int i = 0; i < targetValues.length; i++) {
                float y = targetValues[i];
                if (!Float.isFinite(y) || y < 0.0f || y > 1.0f) {
                    throw new IllegalArgumentException(
                            "binaryCrossEntropyWithLogits target at index " + i
                                    + " must be finite and in [0, 1], got " + y);
                }
            }
        }
        Variable stableLogExp = logits.abs().mul(-1.0f).exp().add(1.0f).log();
        return logits.relu().sub(logits.mul(targets)).add(stableLogExp).mean();
    }

    /**
     * Numerically stable multi-class cross-entropy loss with logits and soft/one-hot
     * target probabilities along the last dimension:
     * {@code -mean_samples(sum_classes(targets * logSoftmax(logits, -1)))}.
     *
     * <p>Accepts logits of rank &ge; 2 (e.g. {@code [batch, classes]} or
     * {@code [batch, seq, vocab]}) and {@code targets} with the exact same shape.</p>
     */
    public static Variable crossEntropyWithLogits(Variable logits, Variable targets) {
        Objects.requireNonNull(logits, "logits must not be null");
        Objects.requireNonNull(targets, "targets must not be null");
        long[] dims = logits.value().shape().dims();
        if (dims.length < 2) {
            throw new IllegalArgumentException(
                    "crossEntropyWithLogits requires logits rank >= 2, got " + Arrays.toString(dims));
        }
        long[] targetDims = targets.value().shape().dims();
        if (!Arrays.equals(dims, targetDims)) {
            throw new IllegalArgumentException(
                    "crossEntropyWithLogits requires logits and targets to have identical shape; got "
                            + Arrays.toString(dims) + " vs " + Arrays.toString(targetDims));
        }
        int lastDim = dims.length - 1;
        Variable logProbs = logits.logSoftmax(lastDim);
        return targets.mul(logProbs).sum(lastDim, false).mean().mul(-1.0f);
    }

    /**
     * Numerically stable multi-class cross-entropy loss with logits and integer
     * class indices (one index per leading sample position).
     *
     * <p>For logits of shape {@code [..., numClasses]}, {@code targetClassIndices.length}
     * must equal the product of all leading dimensions, and each index must be in
     * {@code [0, numClasses)}.</p>
     */
    public static Variable crossEntropyWithLogits(Variable logits, int[] targetClassIndices) {
        Objects.requireNonNull(logits, "logits must not be null");
        Objects.requireNonNull(targetClassIndices, "targetClassIndices must not be null");
        long[] dims = logits.value().shape().dims();
        if (dims.length < 2) {
            throw new IllegalArgumentException(
                    "crossEntropyWithLogits requires logits rank >= 2, got " + Arrays.toString(dims));
        }
        int numClasses = Math.toIntExact(dims[dims.length - 1]);
        long sampleCountLong = 1;
        for (int i = 0; i < dims.length - 1; i++) {
            sampleCountLong = Math.multiplyExact(sampleCountLong, dims[i]);
        }
        int sampleCount = Math.toIntExact(sampleCountLong);
        if (targetClassIndices.length != sampleCount) {
            throw new IllegalArgumentException(
                    "Expected " + sampleCount + " target class indices for logits shape "
                            + Arrays.toString(dims) + ", got " + targetClassIndices.length);
        }
        int oneHotSize = Math.multiplyExact(sampleCount, numClasses);
        float[] oneHot = new float[oneHotSize];
        for (int s = 0; s < sampleCount; s++) {
            int cls = targetClassIndices[s];
            if (cls < 0 || cls >= numClasses) {
                throw new IllegalArgumentException(
                        "Target class index " + cls + " out of range [0, " + numClasses + ") at sample " + s);
            }
            oneHot[s * numClasses + cls] = 1.0f;
        }
        AutogradContext ctx = logits.autogradContext();
        Tensor oneHotTensor = TensorFactory.of(oneHot, logits.value().backend(), dims);
        Variable targets = ctx.constant(oneHotTensor);
        return crossEntropyWithLogits(logits, targets);
    }
}
