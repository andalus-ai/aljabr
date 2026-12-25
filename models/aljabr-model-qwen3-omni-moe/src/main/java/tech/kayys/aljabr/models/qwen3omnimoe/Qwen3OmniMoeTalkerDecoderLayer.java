package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.cache.KVCacheAttentionBackend;
import tech.kayys.aljabr.cache.KVCacheSession;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.GroupedQueryAttention;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.nn.RMSNorm;
import tech.kayys.aljabr.core.nn.RotaryEmbedding;
import tech.kayys.aljabr.core.nn.RotaryEmbeddingConfig;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * One pre-normalized Qwen3-Omni Talker decoder block.
 *
 * <p>Attention uses the shared Aljabr GQA, per-head RMSNorm, and split-half
 * RoPE modules. The Qwen-specific residual ordering and sparse MoE feed-forward
 * composition remain in this model adapter.</p>
 *
 * <p>Checkpoint tensors are transferred to the child modules during
 * construction. This layer owns them and releases them when closed.</p>
 */
public final class Qwen3OmniMoeTalkerDecoderLayer extends NNModule {
    private final int hiddenSize;
    private final int queryWidth;
    private final int queryHeads;
    private final int keyValueHeads;
    private final int headDimension;

    private final RMSNorm inputNorm;
    private final Linear queryProjection;
    private final Linear keyProjection;
    private final Linear valueProjection;
    private final RMSNorm queryNorm;
    private final RMSNorm keyNorm;
    private final RotaryEmbedding rotaryEmbedding;
    private final GroupedQueryAttention attention;
    private final Linear outputProjection;
    private final RMSNorm postAttentionNorm;
    private final Qwen3OmniMoeTalkerSparseMoeBlock sparseMoe;

    public Qwen3OmniMoeTalkerDecoderLayer(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            int layerIndex,
            Map<String, Tensor> checkpointParameters) {
        super(backendOf(talker, layerIndex, checkpointParameters));
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(checkpointParameters, "checkpointParameters");
        Qwen3OmniMoeConfig.TextConfig config = talker.text();
        if (layerIndex < 0 || layerIndex >= config.layers()) {
            throw new IllegalArgumentException("layerIndex is outside configured Talker layers");
        }
        hiddenSize = config.hiddenSize();
        queryHeads = config.attentionHeads();
        keyValueHeads = config.keyValueHeads();
        headDimension = config.headDimension();
        queryWidth = Math.multiplyExact(queryHeads, headDimension);
        int keyValueWidth = Math.multiplyExact(keyValueHeads, headDimension);
        if (queryHeads % keyValueHeads != 0) {
            throw new IllegalArgumentException("query heads must be divisible by key/value heads");
        }

        String prefix = "model.layers." + layerIndex + ".";
        validateParameterShapes(checkpointParameters, prefix, computeBackend(),
                hiddenSize, queryWidth, keyValueWidth, headDimension,
                config.experts(), config.moeIntermediateSize(),
                config.sharedExpertIntermediateSize());

        inputNorm = registerModule("inputNorm",
                new RMSNorm(required(checkpointParameters, prefix + "input_layernorm.weight"),
                        (float) config.rmsNormEpsilon()));
        queryProjection = registerModule("queryProjection",
                new Linear(required(checkpointParameters, prefix + "self_attn.q_proj.weight"), null));
        keyProjection = registerModule("keyProjection",
                new Linear(required(checkpointParameters, prefix + "self_attn.k_proj.weight"), null));
        valueProjection = registerModule("valueProjection",
                new Linear(required(checkpointParameters, prefix + "self_attn.v_proj.weight"), null));
        queryNorm = registerModule("queryNorm",
                new RMSNorm(required(checkpointParameters, prefix + "self_attn.q_norm.weight"),
                        (float) config.rmsNormEpsilon()));
        keyNorm = registerModule("keyNorm",
                new RMSNorm(required(checkpointParameters, prefix + "self_attn.k_norm.weight"),
                        (float) config.rmsNormEpsilon()));
        rotaryEmbedding = registerModule("rotaryEmbedding",
                new RotaryEmbedding(computeBackend(), headDimension,
                        config.maximumPositions(),
                        new RotaryEmbeddingConfig(headDimension, (float) config.ropeTheta(),
                                RotaryEmbeddingConfig.Pairing.NEOX_HALF_SPLIT,
                                RotaryEmbeddingConfig.Scaling.none())));
        attention = registerModule("attention",
                new GroupedQueryAttention(computeBackend(), queryHeads, keyValueHeads, headDimension));
        outputProjection = registerModule("outputProjection",
                new Linear(required(checkpointParameters, prefix + "self_attn.o_proj.weight"), null));
        postAttentionNorm = registerModule("postAttentionNorm",
                new RMSNorm(required(checkpointParameters, prefix + "post_attention_layernorm.weight"),
                        (float) config.rmsNormEpsilon()));

        // Qwen3-Omni Talker config defaults norm_topk_prob to false.
        sparseMoe = registerModule("sparseMoe",
                new Qwen3OmniMoeTalkerSparseMoeBlock(talker, layerIndex, checkpointParameters, false));
    }

    /**
     * Runs the block on flattened {@code [tokens, hiddenSize]} states with
     * sequential positions beginning at zero.
     */
    @Override
    public Tensor forward(Tensor hiddenStates) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        validateInputBackend(hiddenStates);
        if (hiddenStates.shape().rank() != 2
                || hiddenStates.shape().dim(0) <= 0
                || hiddenStates.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException(
                    "hiddenStates must have shape [tokens, " + hiddenSize + "]");
        }
        int tokens = Math.toIntExact(hiddenStates.shape().dim(0));
        long[] positions = new long[tokens];
        for (int index = 0; index < tokens; index++) positions[index] = index;
        return forward(hiddenStates, positions);
    }

    /**
     * Runs the block on {@code [tokens, hiddenSize]} states with caller-supplied
     * position IDs. KV-cache and incremental decoding are intentionally not
     * part of this single-invocation layer contract.
     */
    public Tensor forward(Tensor hiddenStates, long[] positionIds) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        Objects.requireNonNull(positionIds, "positionIds");
        validateInputBackend(hiddenStates);
        if (hiddenStates.shape().rank() != 2
                || hiddenStates.shape().dim(0) <= 0
                || hiddenStates.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException(
                    "hiddenStates must have shape [tokens, " + hiddenSize + "]");
        }
        int tokens = Math.toIntExact(hiddenStates.shape().dim(0));
        if (positionIds.length != tokens) {
            throw new IllegalArgumentException("positionIds length must equal token count");
        }

        try (Tensor normalized = inputNorm.forward(hiddenStates);
             Tensor query = queryProjection.forward(normalized);
             Tensor key = keyProjection.forward(normalized);
             Tensor value = valueProjection.forward(normalized);
             Tensor queryHeadTensor = query.reshape(new long[]{1, tokens, this.queryHeads, headDimension}).transpose(1, 2);
             Tensor keyHeadTensor = key.reshape(new long[]{1, tokens, keyValueHeads, headDimension}).transpose(1, 2);
             Tensor valueHeadTensor = value.reshape(new long[]{1, tokens, keyValueHeads, headDimension}).transpose(1, 2);
             Tensor normalizedQuery = queryNorm.forward(queryHeadTensor);
             Tensor normalizedKey = keyNorm.forward(keyHeadTensor);
             Tensor attended = attention.forward(
                     normalizedQuery, normalizedKey, valueHeadTensor, null, true,
                     rotaryEmbedding, positionIds);
             Tensor mergedHeads = attended.transpose(1, 2);
             Tensor merged = mergedHeads.reshape(new long[]{tokens, queryWidth});
             Tensor projected = outputProjection.forward(merged);
             Tensor afterAttention = hiddenStates.add(projected);
             Tensor normalizedFeedForward = postAttentionNorm.forward(afterAttention);
             Tensor feedForward = sparseMoe.forward(normalizedFeedForward)) {
            return afterAttention.add(feedForward);
        }
    }

    /**
     * Runs one decode position and appends this layer's rotated K and V vectors
     * to the sequence-scoped cache. The session is committed by the decoder
     * only after every layer has completed the position.
     */
    public Tensor forwardIncremental(Tensor hiddenStates,
            KVCacheSession cacheSession,
            int position, int layerIndex) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        Objects.requireNonNull(cacheSession, "cacheSession");
        validateInputBackend(hiddenStates);
        if (hiddenStates.shape().rank() != 2
                || hiddenStates.shape().dim(0) != 1
                || hiddenStates.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException(
                    "incremental hiddenStates must have shape [1, " + hiddenSize + "]");
        }
        if (layerIndex < 0 || position < 0
                || position >= cacheSession.layout().maxSequenceLength()) {
            throw new IllegalArgumentException("layer index or position exceeds KV cache bounds");
        }
        if (position != cacheSession.committedLength()) {
            throw new IllegalArgumentException("position must equal the KV cache committed length");
        }
        if (cacheSession.layout().layerCount() <= layerIndex
                || cacheSession.layout().kvHeads(layerIndex) != keyValueHeads
                || cacheSession.layout().headDimension(layerIndex) != headDimension) {
            throw new IllegalArgumentException("KV cache geometry does not match Talker layer " + layerIndex);
        }

        try (Tensor normalized = inputNorm.forward(hiddenStates);
             Tensor query = queryProjection.forward(normalized);
             Tensor key = keyProjection.forward(normalized);
             Tensor value = valueProjection.forward(normalized);
             Tensor queryHeadsTensor = query.reshape(new long[]{1, 1, queryHeads, headDimension})
                     .transpose(1, 2);
             Tensor keyHeadsTensor = key.reshape(new long[]{1, 1, keyValueHeads, headDimension})
                     .transpose(1, 2);
             Tensor valueHeadsTensor = value.reshape(new long[]{1, 1, keyValueHeads, headDimension})
                     .transpose(1, 2);
             Tensor normalizedQuery = queryNorm.forward(queryHeadsTensor);
             Tensor normalizedKey = keyNorm.forward(keyHeadsTensor)) {
            RotaryEmbedding.QueryKey rotated = rotaryEmbedding.apply(
                    normalizedQuery, normalizedKey, new long[]{position});
            try (Tensor rotatedQuery = rotated.query();
                 Tensor rotatedKey = rotated.key()) {
                cacheSession.write(layerIndex, position,
                        rotatedKey.toFloatArray(), 0, valueHeadsTensor.toFloatArray(), 0);
                int sequenceLength = position + 1;
                Tensor attended = attentionFromCache(
                        rotatedQuery, cacheSession, layerIndex, position, sequenceLength);
                try (attended;
                     Tensor mergedHeads = attended.transpose(1, 2);
                     Tensor merged = mergedHeads.reshape(new long[]{1, queryWidth});
                     Tensor projected = outputProjection.forward(merged);
                     Tensor afterAttention = hiddenStates.add(projected);
                     Tensor normalizedFeedForward = postAttentionNorm.forward(afterAttention);
                     Tensor feedForward = sparseMoe.forward(normalizedFeedForward)) {
                    return afterAttention.add(feedForward);
                }
            }
        }
    }

    /**
     * Uses a backend's cache-native attention capability when available. The
     * portable fallback materializes the visible K/V prefix as dense tensors.
     */
    private Tensor attentionFromCache(
            Tensor rotatedQuery,
            KVCacheSession cacheSession,
            int layerIndex,
            int position,
            int sequenceLength) {
        if (computeBackend() instanceof KVCacheAttentionBackend cacheAttention) {
            float[] queryValues = rotatedQuery.toFloatArray();
            float[] outputValues = new float[queryValues.length];
            for (int head = 0; head < queryHeads; head++) {
                int offset = Math.multiplyExact(head, headDimension);
                float[] queryHead = java.util.Arrays.copyOfRange(
                        queryValues, offset, offset + headDimension);
                float[] outputHead = cacheAttention.attentionFromCache(
                        cacheSession, layerIndex, queryHead, head, queryHeads,
                        position, 0, sequenceLength, false);
                System.arraycopy(outputHead, 0, outputValues, offset, headDimension);
            }
            return TensorFactory.of(outputValues, computeBackend(),
                    1, queryHeads, 1, headDimension);
        }

        int cacheElements = Math.multiplyExact(sequenceLength,
                Math.multiplyExact(keyValueHeads, headDimension));
        float[] cachedKeys = new float[cacheElements];
        float[] cachedValues = new float[cacheElements];
        cacheSession.readKeyRangeForAttention(layerIndex, 0, sequenceLength, cachedKeys, 0);
        cacheSession.readValueRangeForAttention(layerIndex, 0, sequenceLength, cachedValues, 0);
        try (Tensor keySequence = TensorFactory.of(
                     cachedKeys, computeBackend(), 1, sequenceLength, keyValueHeads, headDimension);
             Tensor valueSequence = TensorFactory.of(
                     cachedValues, computeBackend(), 1, sequenceLength, keyValueHeads, headDimension);
             Tensor cachedKeyHeads = keySequence.transpose(1, 2);
             Tensor cachedValueHeads = valueSequence.transpose(1, 2)) {
            return attention.forward(rotatedQuery, cachedKeyHeads, cachedValueHeads, null, false);
        }
    }

    private static ComputeBackend backendOf(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            int layerIndex,
            Map<String, Tensor> parameters) {
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(parameters, "checkpointParameters");
        if (layerIndex < 0 || layerIndex >= talker.text().layers()) {
            throw new IllegalArgumentException("layerIndex is outside configured Talker layers");
        }
        String key = "model.layers." + layerIndex + ".input_layernorm.weight";
        return required(parameters, key).backend();
    }

    private static Tensor required(Map<String, Tensor> parameters, String name) {
        return Objects.requireNonNull(parameters.get(name), "Missing checkpoint parameter: " + name);
    }

    private static void validateParameterShapes(
            Map<String, Tensor> parameters,
            String prefix,
            ComputeBackend backend,
            int hidden,
            int queryWidth,
            int keyValueWidth,
            int headDimension,
            int experts,
            int moeIntermediate,
            int sharedIntermediate) {
        requireShape(parameters, prefix + "input_layernorm.weight", backend, hidden);
        requireShape(parameters, prefix + "self_attn.q_proj.weight", backend, queryWidth, hidden);
        requireShape(parameters, prefix + "self_attn.k_proj.weight", backend, keyValueWidth, hidden);
        requireShape(parameters, prefix + "self_attn.v_proj.weight", backend, keyValueWidth, hidden);
        requireShape(parameters, prefix + "self_attn.q_norm.weight", backend, headDimension);
        requireShape(parameters, prefix + "self_attn.k_norm.weight", backend, headDimension);
        requireShape(parameters, prefix + "self_attn.o_proj.weight", backend, hidden, queryWidth);
        requireShape(parameters, prefix + "post_attention_layernorm.weight", backend, hidden);
        requireShape(parameters, prefix + "mlp.gate.weight", backend, experts, hidden);
        requireShape(parameters, prefix + "mlp.experts.gate_up_proj",
                backend, experts, Math.multiplyExact(2, moeIntermediate), hidden);
        requireShape(parameters, prefix + "mlp.experts.down_proj",
                backend, experts, hidden, moeIntermediate);
        requireShape(parameters, prefix + "mlp.shared_expert.gate_proj.weight",
                backend, sharedIntermediate, hidden);
        requireShape(parameters, prefix + "mlp.shared_expert.up_proj.weight",
                backend, sharedIntermediate, hidden);
        requireShape(parameters, prefix + "mlp.shared_expert.down_proj.weight",
                backend, hidden, sharedIntermediate);
        requireShape(parameters, prefix + "mlp.shared_expert_gate.weight", backend, 1, hidden);
    }

    private static void requireShape(
            Map<String, Tensor> parameters,
            String name,
            ComputeBackend backend,
            long... dimensions) {
        Tensor tensor = required(parameters, name);
        if (tensor.backend() != backend) {
            throw new IllegalArgumentException("Checkpoint parameter '" + name + "' uses a different backend");
        }
        if (!java.util.Arrays.equals(tensor.shape().dims(), dimensions)) {
            throw new IllegalArgumentException("Checkpoint parameter '" + name + "' must have shape "
                    + java.util.Arrays.toString(dimensions) + ", got " + tensor.shape());
        }
    }

    public int hiddenSize() { return hiddenSize; }
    public int queryHeads() { return queryHeads; }
    public int keyValueHeads() { return keyValueHeads; }
    public int headDimension() { return headDimension; }
    public int queryWidth() { return queryWidth; }
}
