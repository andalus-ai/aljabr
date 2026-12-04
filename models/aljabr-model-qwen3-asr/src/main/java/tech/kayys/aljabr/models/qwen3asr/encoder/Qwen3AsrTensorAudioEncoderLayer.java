package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.LayerNorm;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.MultiHeadSelfAttention;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

/**
 * Tensor-backed Qwen3-ASR acoustic transformer layer.
 *
 * <p>Attention uses Aljabr's reusable packed-sequence multi-head self-attention
 * primitive. Qwen3-ASR retains ownership of its pre-normalization, feed-forward
 * block, checkpoint mapping, and model-specific attention-window boundaries.</p>
 *
 * <p>The constructor takes ownership of the retained parameter handles. Use
 * {@link Qwen3AsrAudioEncoderLayerFactory} to construct instances from a
 * borrowed checkpoint parameter map.</p>
 */
public final class Qwen3AsrTensorAudioEncoderLayer implements AutoCloseable {
    private final int hiddenSize;
    private final LayerNorm attentionNorm;
    private final MultiHeadSelfAttention attention;
    private final LayerNorm feedForwardNorm;
    private final Linear feedForwardInput;
    private final Linear feedForwardOutput;
    private final ComputeBackend backend;

    Qwen3AsrTensorAudioEncoderLayer(AudioEncoderConfig config, Map<String, Tensor> owned) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(owned, "owned");
        hiddenSize = config.modelDimension();
        backend = owned.values().iterator().next().backend();

        attentionNorm = new LayerNorm(owned.get("attention_norm.scale"),
                owned.get("attention_norm.bias"), 1.0e-5f);
        attention = new MultiHeadSelfAttention(
                owned.get("attention.query.weight"), owned.get("attention.query.bias"),
                owned.get("attention.key.weight"), owned.get("attention.key.bias"),
                owned.get("attention.value.weight"), owned.get("attention.value.bias"),
                owned.get("attention.output.weight"), owned.get("attention.output.bias"),
                config.attentionHeads(), hiddenSize / config.attentionHeads());
        feedForwardNorm = new LayerNorm(owned.get("feed_forward_norm.scale"),
                owned.get("feed_forward_norm.bias"), 1.0e-5f);
        feedForwardInput = new Linear(owned.get("feed_forward.input.weight"),
                owned.get("feed_forward.input.bias"));
        feedForwardOutput = new Linear(owned.get("feed_forward.output.weight"),
                owned.get("feed_forward.output.bias"));
    }

    /**
     * Computes a packed batch of token states.
     *
     * @param hiddenStates [totalTokens, hiddenSize]
     * @param cumulativeSequenceLengths boundaries starting at zero, ending at
     *        totalTokens, and strictly increasing
     * @return newly owned [totalTokens, hiddenSize] tensor
     */
    public Tensor compute(Tensor hiddenStates, int[] cumulativeSequenceLengths) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        validate(hiddenStates, cumulativeSequenceLengths);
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

    private void validate(Tensor input, int[] boundaries) {
        if (input.shape().rank() != 2 || input.shape().dim(0) <= 0
                || input.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException("hiddenStates must have shape [tokens, " + hiddenSize + "]");
        }
        if (input.backend() != backend) {
            throw new IllegalArgumentException("hiddenStates must use the checkpoint parameter backend");
        }
        if (boundaries == null || boundaries.length < 2 || boundaries[0] != 0
                || boundaries[boundaries.length - 1] != input.shape().dim(0)) {
            throw new IllegalArgumentException("sequence boundaries must start at zero and end at token count");
        }
        for (int i = 1; i < boundaries.length; i++) {
            if (boundaries[i] <= boundaries[i - 1]) {
                throw new IllegalArgumentException("sequence boundaries must be strictly increasing");
            }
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
