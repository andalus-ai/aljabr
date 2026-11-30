package tech.kayys.aljabr.models.qwen3asr.bridge;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOwnership;

/**
 * Replaces the single Qwen3-ASR audio placeholder embedding with the sequence
 * of projected acoustic states expected by the Qwen text decoder.
 *
 * <p>The text embedding table and decoder remain owned by the shared Qwen
 * backbone. This bridge only performs multimodal sequence assembly.</p>
 */
public final class Qwen3AsrAudioTextBridge {
    private Qwen3AsrAudioTextBridge() {
    }

    /**
     * Splices one audio sequence into one token-embedding sequence.
     *
     * @param textEmbeddings [tokenCount, hiddenSize] text embedding output
     * @param tokenIds token IDs used to produce textEmbeddings
     * @param audioEmbeddings [audioTokenCount, hiddenSize] projected audio states
     * @param audioTokenId the single placeholder token to replace
     * @return an independently owned expanded embedding sequence and metadata
     */
    public static BridgeOutput splice(Tensor textEmbeddings, int[] tokenIds,
            Tensor audioEmbeddings, int audioTokenId) {
        Objects.requireNonNull(textEmbeddings, "textEmbeddings");
        Objects.requireNonNull(tokenIds, "tokenIds");
        Objects.requireNonNull(audioEmbeddings, "audioEmbeddings");
        if (audioTokenId < 0) throw new IllegalArgumentException("audioTokenId must be non-negative");
        if (textEmbeddings.shape().rank() != 2 || audioEmbeddings.shape().rank() != 2) {
            throw new IllegalArgumentException("text and audio embeddings must be rank-two tensors");
        }
        int tokenCount = Math.toIntExact(textEmbeddings.shape().dim(0));
        int hiddenSize = Math.toIntExact(textEmbeddings.shape().dim(1));
        int audioTokenCount = Math.toIntExact(audioEmbeddings.shape().dim(0));
        if (tokenIds.length != tokenCount) {
            throw new IllegalArgumentException("tokenIds length must match text embedding rows");
        }
        if (audioTokenCount <= 0 || audioEmbeddings.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException("audio embeddings must have positive rows and matching hidden size");
        }
        if (textEmbeddings.backend() != audioEmbeddings.backend()) {
            throw new IllegalArgumentException("text and audio embeddings must use the same backend");
        }
        if (textEmbeddings.dtype() != audioEmbeddings.dtype()) {
            throw new IllegalArgumentException("text and audio embeddings must use the same dtype");
        }

        int marker = -1;
        for (int index = 0; index < tokenIds.length; index++) {
            if (tokenIds[index] == audioTokenId) {
                if (marker >= 0) throw new IllegalArgumentException("exactly one audio placeholder is supported");
                marker = index;
            }
        }
        if (marker < 0) throw new IllegalArgumentException("audio placeholder token was not found");

        List<Tensor> segments = new ArrayList<>(3);
        try (Tensor prefix = marker == 0 ? null
                     : textEmbeddings.slice(new long[]{0, 0}, new long[]{marker, hiddenSize});
             Tensor suffix = marker == tokenCount - 1 ? null
                     : textEmbeddings.slice(new long[]{marker + 1L, 0},
                             new long[]{tokenCount - marker - 1L, hiddenSize})) {
            if (prefix != null) segments.add(prefix);
            segments.add(audioEmbeddings);
            if (suffix != null) segments.add(suffix);
            Tensor expanded = segments.size() == 1
                    ? TensorOwnership.retain(audioEmbeddings)
                    : Tensor.cat(segments, 0);
            int[] expandedTokenIds = new int[Math.addExact(tokenCount - 1, audioTokenCount)];
            System.arraycopy(tokenIds, 0, expandedTokenIds, 0, marker);
            Arrays.fill(expandedTokenIds, marker, marker + audioTokenCount, audioTokenId);
            System.arraycopy(tokenIds, marker + 1, expandedTokenIds,
                    marker + audioTokenCount, tokenCount - marker - 1);
            return new BridgeOutput(expanded, expandedTokenIds, marker, audioTokenCount);
        }
    }

    /** Caller owns the expanded tensor and must close this result. */
    public record BridgeOutput(Tensor embeddings, int[] tokenIds,
            int audioStart, int audioTokenCount) implements AutoCloseable {
        public BridgeOutput {
            Objects.requireNonNull(embeddings, "embeddings");
            tokenIds = Objects.requireNonNull(tokenIds, "tokenIds").clone();
            if (audioStart < 0 || audioTokenCount <= 0) {
                throw new IllegalArgumentException("invalid audio span");
            }
        }
        @Override public int[] tokenIds() { return tokenIds.clone(); }
        @Override public void close() { embeddings.release(); }
    }
}
