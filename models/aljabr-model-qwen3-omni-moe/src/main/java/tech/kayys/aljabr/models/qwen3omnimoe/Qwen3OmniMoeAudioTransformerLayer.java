package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.nn.LayerNorm;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.MultiHeadSelfAttention;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Qwen3-Omni audio encoder block.
 *
 * <p>Owns the model-specific pre-normalization and GELU feed-forward
 * arrangement while delegating generic packed multi-head attention to
 * Aljabr's reusable neural-network primitives.</p>
 */
public final class Qwen3OmniMoeAudioTransformerLayer implements AutoCloseable {
    private final LayerNorm attentionNorm;
    private final MultiHeadSelfAttention attention;
    private final LayerNorm feedForwardNorm;
    private final Linear feedForwardInput;
    private final Linear feedForwardOutput;

    Qwen3OmniMoeAudioTransformerLayer(
            Qwen3OmniMoeConfig.AudioEncoderConfig config, Map<String, Tensor> owned) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(owned, "owned");
        attentionNorm = new LayerNorm(owned.get("attention_norm.weight"),
                owned.get("attention_norm.bias"), 1.0e-5f);
        attention = new MultiHeadSelfAttention(
                owned.get("attention.query.weight"), owned.get("attention.query.bias"),
                owned.get("attention.key.weight"), owned.get("attention.key.bias"),
                owned.get("attention.value.weight"), owned.get("attention.value.bias"),
                owned.get("attention.output.weight"), owned.get("attention.output.bias"),
                config.attentionHeads(), config.modelDimension() / config.attentionHeads());
        feedForwardNorm = new LayerNorm(owned.get("feed_forward_norm.weight"),
                owned.get("feed_forward_norm.bias"), 1.0e-5f);
        feedForwardInput = new Linear(owned.get("feed_forward.input.weight"),
                owned.get("feed_forward.input.bias"));
        feedForwardOutput = new Linear(owned.get("feed_forward.output.weight"),
                owned.get("feed_forward.output.bias"));
    }

    /**
     * @param hiddenStates packed token states [totalTokens, modelDimension]
     * @param cumulativeSequenceLengths boundaries for independent attention windows
     * @return newly owned [totalTokens, modelDimension] tensor
     */
    public Tensor compute(Tensor hiddenStates, int[] cumulativeSequenceLengths) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        try (Tensor normalized = attentionNorm.forward(hiddenStates);
             Tensor attended = attention.forward(normalized, cumulativeSequenceLengths);
             Tensor afterAttention = hiddenStates.add(attended);
             Tensor normalizedFeedForward = feedForwardNorm.forward(afterAttention);
             Tensor expanded = feedForwardInput.forward(normalizedFeedForward);
             Tensor activated = expanded.gelu();
             Tensor contracted = feedForwardOutput.forward(activated)) {
            return afterAttention.add(contracted);
        }
    }

    @Override
    public void close() {
        attentionNorm.close();
        attention.close();
        feedForwardNorm.close();
        feedForwardInput.close();
        feedForwardOutput.close();
    }
}
