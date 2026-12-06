package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Portable greedy sampler for one-row code-predictor logits.
 *
 * <p>This baseline materializes logits as a host float array. Backend-native
 * top-k/top-p or stochastic samplers can implement {@link CodePredictorSampler}
 * without changing the autoregressive controller.</p>
 */
public final class GreedyCodePredictorSampler implements CodePredictorSampler {
    @Override
    public int sample(Tensor logits, int codeGroup) {
        Objects.requireNonNull(logits, "logits");
        if (logits.shape().rank() != 2 || logits.shape().dim(0) != 1
                || logits.shape().dim(1) <= 0) {
            throw new IllegalArgumentException("logits must have shape [1, vocabularySize]");
        }
        float[] values = logits.toFloatArray();
        int bestIndex = -1;
        float bestValue = Float.NEGATIVE_INFINITY;
        for (int index = 0; index < values.length; index++) {
            float value = values[index];
            if (!Float.isFinite(value)) {
                throw new IllegalStateException(
                        "Non-finite logit at index " + index + " for code group " + codeGroup);
            }
            if (bestIndex < 0 || value > bestValue) {
                bestIndex = index;
                bestValue = value;
            }
        }
        return bestIndex;
    }
}
