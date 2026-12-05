package tech.kayys.aljabr.core.nn;

import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;

/** Root-mean-square normalization over the final input dimension. */
public final class RMSNorm extends NNModule {
    private final int normalizedSize;
    private final float epsilon;

    /** Takes ownership of the checkpoint-backed scale tensor. */
    public RMSNorm(Tensor weight, float epsilon) {
        super(Objects.requireNonNull(weight, "weight").backend());
        if (weight.shape().rank() != 1 || weight.shape().dim(0) <= 0) {
            throw new IllegalArgumentException("RMSNorm weight must have shape [normalizedSize]");
        }
        if (!Float.isFinite(epsilon) || epsilon <= 0.0f) {
            throw new IllegalArgumentException("epsilon must be finite and positive");
        }
        normalizedSize = Math.toIntExact(weight.shape().dim(0));
        this.epsilon = epsilon;
        registerParameter("weight", weight);
    }

    @Override
    public Tensor forward(Tensor input) {
        Objects.requireNonNull(input, "input");
        validateInputBackend(input);
        if (input.shape().rank() < 1 || input.shape().dim(input.shape().rank() - 1) != normalizedSize) {
            throw new IllegalArgumentException(
                    "input final dimension must equal RMSNorm normalized size " + normalizedSize);
        }
        return input.rmsNorm(parameters.get("weight"), epsilon);
    }

    public int normalizedSize() { return normalizedSize; }
    public float epsilon() { return epsilon; }
}
