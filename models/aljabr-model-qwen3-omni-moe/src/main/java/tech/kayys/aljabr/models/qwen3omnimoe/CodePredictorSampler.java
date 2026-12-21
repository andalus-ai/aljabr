package tech.kayys.aljabr.models.qwen3omnimoe;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Selects one residual codec token from a single code-predictor logits row.
 *
 * <p>The logits tensor is borrowed and has shape [1, vocabularySize]. A
 * sampler must not release or retain it beyond the call unless it explicitly
 * creates its own retained handle.</p>
 */
@FunctionalInterface
public interface CodePredictorSampler {
    /**
     * @param logits logits for the requested residual code group
     * @param codeGroup absolute code-group index (0..G-1); zero is the Talker codec head
     * @return selected vocabulary token ID
     */
    int sample(Tensor logits, int codeGroup);
}
