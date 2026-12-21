package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Shared Talker codec projection and lookup table.
 *
 * <p>Qwen3-Omni ties {@code codec_head.weight} to
 * {@code model.codec_embedding.weight}. This component owns that single
 * checkpoint tensor and uses it for both projection and embedding lookup,
 * avoiding duplicate parameter ownership.</p>
 *
 * <p>The constructor takes ownership of {@code codecWeight}. Inputs to
 * {@link #logits(Tensor)} and {@link #createFrame(int, Tensor, Tensor)} are
 * borrowed. The embedding returned in a frame is newly allocated and owned
 * by the caller; the final Talker hidden state remains borrowed.</p>
 */
public final class Qwen3OmniMoeTalkerCodecHead implements AutoCloseable {
    private final Tensor codecWeight;
    private final int vocabularySize;
    private final int hiddenSize;
    private boolean closed;

    public Qwen3OmniMoeTalkerCodecHead(Tensor codecWeight) {
        this.codecWeight = Objects.requireNonNull(codecWeight, "codecWeight");
        if (codecWeight.shape().rank() != 2
                || codecWeight.shape().dim(0) <= 0
                || codecWeight.shape().dim(1) <= 0) {
            throw new IllegalArgumentException("codecWeight must have shape [vocabularySize, hiddenSize]");
        }
        vocabularySize = Math.toIntExact(codecWeight.shape().dim(0));
        hiddenSize = Math.toIntExact(codecWeight.shape().dim(1));
    }

    /** Projects one or more Talker hidden states to codec logits. */
    public Tensor logits(Tensor hiddenStates) {
        ensureOpen();
        validateHidden(hiddenStates);
        try (Tensor transposedWeight = codecWeight.transpose(0, 1)) {
            return hiddenStates.matmul(transposedWeight);
        }
    }

    /**
     * Creates the code-predictor handoff after the layer-0 codec ID has been
     * selected. {@code codeIds} must contain that one ID with shape [1].
     *
     * <p>The returned frame owns neither tensor: its embedding is caller-owned,
     * and {@code finalHiddenState} remains borrowed from the Talker.</p>
     */
    public Qwen3OmniMoeTalkerFrameOutput createFrame(
            int layer0Code, Tensor codeIds, Tensor finalHiddenState) {
        ensureOpen();
        if (layer0Code < 0 || layer0Code >= vocabularySize) {
            throw new IllegalArgumentException("layer0Code is outside the Talker codec vocabulary");
        }
        Objects.requireNonNull(codeIds, "codeIds");
        if (codeIds.backend() != codecWeight.backend()
                || codeIds.shape().rank() != 1 || codeIds.shape().dim(0) != 1) {
            throw new IllegalArgumentException("codeIds must use the Talker backend and have shape [1]");
        }
        validateHidden(finalHiddenState);
        Tensor embedding = codeIds.embedding(codecWeight, -1);
        try {
            return new Qwen3OmniMoeTalkerFrameOutput(layer0Code, embedding, finalHiddenState);
        } catch (RuntimeException | Error failure) {
            embedding.release();
            throw failure;
        }
    }

    /** Looks up codec embeddings from the tied output/embedding weight. */
    public Tensor embedTokens(Tensor tokenIds) {
        ensureOpen();
        Objects.requireNonNull(tokenIds, "tokenIds");
        if (tokenIds.backend() != codecWeight.backend()
                || tokenIds.shape().rank() != 1
                || tokenIds.dtype() != tech.kayys.aljabr.core.tensor.DType.I32) {
            throw new IllegalArgumentException("tokenIds must be rank-one I32 on the codec backend");
        }
        for (int tokenId : tokenIds.toIntArray()) {
            if (tokenId < 0 || tokenId >= vocabularySize) {
                throw new IllegalArgumentException("Codec token ID is outside the codec vocabulary");
            }
        }
        return tokenIds.embedding(codecWeight, -1);
    }

    public tech.kayys.aljabr.core.backend.ComputeBackend computeBackend() {
        return codecWeight.backend();
    }

    public int vocabularySize() {
        return vocabularySize;
    }

    public int hiddenSize() {
        return hiddenSize;
    }

    private void validateHidden(Tensor hiddenStates) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        if (hiddenStates.backend() != codecWeight.backend()
                || hiddenStates.shape().rank() != 2
                || hiddenStates.shape().dim(0) != 1
                || hiddenStates.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException(
                    "Talker hidden state must use the codec backend and have shape [1, " + hiddenSize + "]");
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("Talker codec head is closed");
        }
    }

    @Override
    public void close() {
        if (!closed) {
            closed = true;
            codecWeight.release();
        }
    }
}
