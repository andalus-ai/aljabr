package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Qwen3-Omni Talker router: linear expert scores, softmax, and top-k selection.
 *
 * <p>The router owns the supplied {@code [experts, hidden]} checkpoint weight.
 * Selection currently materializes the probability matrix on the host because
 * Aljabr does not yet expose a backend-native top-k/gather contract. The
 * returned scores are detached values; this is an inference routing boundary,
 * not a differentiable training router.</p>
 */
public final class Qwen3OmniMoeTalkerTopKRouter implements AutoCloseable {
    private final ComputeBackend backend;
    private final Tensor weight;
    private final int experts;
    private final int hiddenSize;
    private final int expertsPerToken;
    private final boolean normalizeTopKProbabilities;
    private boolean closed;

    public Qwen3OmniMoeTalkerTopKRouter(
            Tensor weight, int expertsPerToken, boolean normalizeTopKProbabilities) {
        this.weight = Objects.requireNonNull(weight, "weight");
        if (weight.shape().rank() != 2
                || weight.shape().dim(0) <= 0
                || weight.shape().dim(1) <= 0) {
            throw new IllegalArgumentException("router weight must have shape [experts, hidden]");
        }
        this.backend = weight.backend();
        this.experts = Math.toIntExact(weight.shape().dim(0));
        this.hiddenSize = Math.toIntExact(weight.shape().dim(1));
        if (expertsPerToken <= 0 || expertsPerToken > experts) {
            throw new IllegalArgumentException("expertsPerToken must be in [1, experts]");
        }
        this.expertsPerToken = expertsPerToken;
        this.normalizeTopKProbabilities = normalizeTopKProbabilities;
    }

    /**
     * Routes rank-2 token states and returns flattened [tokens, topK] indices
     * and probabilities. Ties are resolved by lower expert index, matching a
     * deterministic stable ordering.
     */
    public Routing route(Tensor hiddenStates) {
        ensureOpen();
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        if (hiddenStates.backend() != backend) {
            throw new IllegalArgumentException("router input uses a different compute backend");
        }
        if (hiddenStates.shape().rank() != 2
                || hiddenStates.shape().dim(0) <= 0
                || hiddenStates.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException(
                    "hiddenStates must have shape [tokens, " + hiddenSize + "]");
        }

        int tokens = Math.toIntExact(hiddenStates.shape().dim(0));
        try (Tensor transposedWeight = weight.transpose(0, 1);
             Tensor logits = hiddenStates.matmul(transposedWeight);
             Tensor probabilities = logits.softmax(-1)) {
            float[] values = probabilities.toFloatArray();
            int[] indices = new int[Math.multiplyExact(tokens, expertsPerToken)];
            float[] scores = new float[indices.length];
            for (int token = 0; token < tokens; token++) {
                select(values, token * experts, indices, scores, token * expertsPerToken);
            }
            return new Routing(tokens, expertsPerToken, indices, scores);
        }
    }

    private void select(float[] probabilities, int offset,
            int[] indices, float[] scores, int outputOffset) {
        // Insertion selection is O(experts * topK), small and deterministic.
        for (int rank = 0; rank < expertsPerToken; rank++) {
            int best = -1;
            float bestValue = Float.NEGATIVE_INFINITY;
            for (int expert = 0; expert < experts; expert++) {
                float candidate = probabilities[offset + expert];
                if (!Float.isFinite(candidate)) {
                    throw new IllegalStateException("router produced a non-finite probability");
                }
                boolean alreadySelected = false;
                for (int previous = 0; previous < rank; previous++) {
                    if (indices[outputOffset + previous] == expert) {
                        alreadySelected = true;
                        break;
                    }
                }
                if (!alreadySelected && (candidate > bestValue
                        || (candidate == bestValue && (best < 0 || expert < best)))) {
                    best = expert;
                    bestValue = candidate;
                }
            }
            if (best < 0) {
                throw new IllegalStateException("unable to select configured number of experts");
            }
            indices[outputOffset + rank] = best;
            scores[outputOffset + rank] = bestValue;
        }

        if (normalizeTopKProbabilities) {
            float sum = 0.0f;
            for (int rank = 0; rank < expertsPerToken; rank++) {
                sum += scores[outputOffset + rank];
            }
            if (!(sum > 0.0f) || !Float.isFinite(sum)) {
                throw new IllegalStateException("selected router probabilities cannot be normalized");
            }
            for (int rank = 0; rank < expertsPerToken; rank++) {
                scores[outputOffset + rank] /= sum;
            }
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("router is closed");
        }
    }

    @Override
    public void close() {
        if (!closed) {
            closed = true;
            weight.release();
        }
    }

    public record Routing(int tokenCount, int expertsPerToken,
            int[] expertIndices, float[] expertWeights) {
        public Routing {
            if (tokenCount <= 0 || expertsPerToken <= 0) {
                throw new IllegalArgumentException("routing dimensions must be positive");
            }
            int expected = Math.multiplyExact(tokenCount, expertsPerToken);
            if (expertIndices == null || expertIndices.length != expected
                    || expertWeights == null || expertWeights.length != expected) {
                throw new IllegalArgumentException("routing arrays must have shape [tokens, topK]");
            }
            expertIndices = expertIndices.clone();
            expertWeights = expertWeights.clone();
        }
        @Override public int[] expertIndices() { return expertIndices.clone(); }
        @Override public float[] expertWeights() { return expertWeights.clone(); }
        public int expertIndex(int token, int rank) {
            return expertIndices[index(token, rank)];
        }
        public float expertWeight(int token, int rank) {
            return expertWeights[index(token, rank)];
        }
        private int index(int token, int rank) {
            if (token < 0 || token >= tokenCount || rank < 0 || rank >= expertsPerToken) {
                throw new IndexOutOfBoundsException("routing coordinate outside [tokens, topK]");
            }
            return token * expertsPerToken + rank;
        }
    }
}
