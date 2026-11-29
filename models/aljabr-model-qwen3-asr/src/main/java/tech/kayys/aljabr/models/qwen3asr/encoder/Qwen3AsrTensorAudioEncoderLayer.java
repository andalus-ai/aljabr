package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.LayerNorm;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.core.tensor.TensorOwnership;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

/**
 * Tensor-backed Qwen3-ASR acoustic transformer layer.
 *
 * <p>All projections and normalization are delegated to Aljabr NN modules.
 * Attention is evaluated independently for each packed sequence interval;
 * this deliberately prevents tokens from separate acoustic windows from
 * attending to one another.</p>
 *
 * <p>The constructor takes ownership of the retained parameter handles. Use
 * {@link Qwen3AsrAudioEncoderLayerFactory} to construct instances from a
 * borrowed checkpoint parameter map.</p>
 */
public final class Qwen3AsrTensorAudioEncoderLayer implements AutoCloseable {
    private final int hiddenSize;
    private final int attentionHeads;
    private final int headSize;
    private final LayerNorm attentionNorm;
    private final Linear query;
    private final Linear key;
    private final Linear value;
    private final Linear attentionOutput;
    private final LayerNorm feedForwardNorm;
    private final Linear feedForwardInput;
    private final Linear feedForwardOutput;
    private final ComputeBackend backend;

    Qwen3AsrTensorAudioEncoderLayer(AudioEncoderConfig config, Map<String, Tensor> owned) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(owned, "owned");
        hiddenSize = config.modelDimension();
        attentionHeads = config.attentionHeads();
        headSize = hiddenSize / attentionHeads;
        backend = owned.values().iterator().next().backend();

        attentionNorm = new LayerNorm(owned.get("attention_norm.scale"),
                owned.get("attention_norm.bias"), 1.0e-5f);
        query = new Linear(owned.get("attention.query.weight"), owned.get("attention.query.bias"));
        key = new Linear(owned.get("attention.key.weight"), owned.get("attention.key.bias"));
        value = new Linear(owned.get("attention.value.weight"), owned.get("attention.value.bias"));
        attentionOutput = new Linear(owned.get("attention.output.weight"), owned.get("attention.output.bias"));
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
             Tensor queries = query.forward(normalized);
             Tensor keys = key.forward(normalized);
             Tensor values = value.forward(normalized);
             Tensor attended = segmentedAttention(queries, keys, values, cumulativeSequenceLengths);
             Tensor projected = attentionOutput.forward(attended);
             Tensor afterAttention = hiddenStates.add(projected);
             Tensor normalizedFeedForward = feedForwardNorm.forward(afterAttention);
             Tensor expanded = feedForwardInput.forward(normalizedFeedForward);
             Tensor activated = expanded.gelu();
             Tensor contracted = feedForwardOutput.forward(activated)) {
            return afterAttention.add(contracted);
        }
    }

    private Tensor segmentedAttention(Tensor queries, Tensor keys, Tensor values, int[] boundaries) {
        long tokenCount = queries.shape().dim(0);
        Tensor assembled = TensorFactory.zeros(backend, tokenCount, hiddenSize);
        try {
            for (int segment = 0; segment < boundaries.length - 1; segment++) {
                int start = boundaries[segment];
                int length = boundaries[segment + 1] - start;
                int[] positions = new int[length];
                for (int i = 0; i < length; i++) positions[i] = start + i;

                try (Tensor qSlice = queries.slice(new long[]{start, 0}, new long[]{length, hiddenSize});
                     Tensor kSlice = keys.slice(new long[]{start, 0}, new long[]{length, hiddenSize});
                     Tensor vSlice = values.slice(new long[]{start, 0}, new long[]{length, hiddenSize});
                     Tensor qHeads = qSlice.reshape(length, attentionHeads, headSize).transpose(0, 1);
                     Tensor kHeads = kSlice.reshape(length, attentionHeads, headSize).transpose(0, 1);
                     Tensor vHeads = vSlice.reshape(length, attentionHeads, headSize).transpose(0, 1);
                     Tensor kTransposed = kHeads.transpose(1, 2);
                     Tensor scores = qHeads.matmul(kTransposed).div((float) Math.sqrt(headSize));
                     Tensor probabilities = scores.softmax(-1);
                     Tensor context = probabilities.matmul(vHeads);
                     Tensor merged = context.transpose(0, 1).reshape(length, hiddenSize);
                     Tensor indices = TensorFactory.of(positions, backend, length);
                     Tensor next = assembled.indexAdd(0, indices, merged)) {
                    assembled.release();
                    assembled = next;
                }
            }
            return assembled;
        } catch (RuntimeException | Error failure) {
            assembled.release();
            throw failure;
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
        query.close();
        key.close();
        value.close();
        attentionOutput.close();
        feedForwardNorm.close();
        feedForwardInput.close();
        feedForwardOutput.close();
    }
}
