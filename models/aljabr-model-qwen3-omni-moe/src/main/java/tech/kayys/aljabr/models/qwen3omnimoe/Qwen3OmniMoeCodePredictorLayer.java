package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.GroupedQueryAttention;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.nn.RMSNorm;
import tech.kayys.aljabr.core.nn.RotaryEmbedding;
import tech.kayys.aljabr.core.nn.RotaryEmbeddingConfig;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * One pre-normalized Qwen3-Omni residual-codebook decoder block.
 *
 * <p>The block composes shared Aljabr RMSNorm, grouped-query attention, RoPE,
 * and linear modules. Qwen-specific checkpoint names, head geometry,
 * normalization placement, and gated-SiLU feed-forward ordering remain here.</p>
 *
 * <p>The supplied parameter tensors are transferred to the child modules
 * during construction. The layer owns and releases them when closed.</p>
 */
public final class Qwen3OmniMoeCodePredictorLayer extends NNModule {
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
    private final Linear gateProjection;
    private final Linear upProjection;
    private final Linear downProjection;

    public Qwen3OmniMoeCodePredictorLayer(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            int layerIndex,
            Map<String, Tensor> checkpointParameters) {
        super(backendOf(talker, layerIndex, checkpointParameters));
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(checkpointParameters, "checkpointParameters");
        Qwen3OmniMoeConfig.CodePredictorConfig config = talker.codePredictor();
        if (layerIndex < 0 || layerIndex >= config.layers()) {
            throw new IllegalArgumentException("layerIndex is outside configured code-predictor layers");
        }
        hiddenSize = config.hiddenSize();
        queryHeads = config.attentionHeads();
        keyValueHeads = config.keyValueHeads();
        headDimension = config.headDimension();
        queryWidth = Math.multiplyExact(queryHeads, headDimension);
        if (queryHeads % keyValueHeads != 0) {
            throw new IllegalArgumentException("query heads must be divisible by key/value heads");
        }

        String prefix = "code_predictor.model.layers." + layerIndex + ".";
        validateParameterShapes(checkpointParameters, prefix, computeBackend(),
                hiddenSize, queryWidth, Math.multiplyExact(keyValueHeads, headDimension),
                headDimension, config.intermediateSize());
        inputNorm = registerModule("inputNorm",
                new RMSNorm(required(checkpointParameters, prefix + "input_layernorm.weight"),
                        (float) talker.text().rmsNormEpsilon()));
        queryProjection = registerModule("queryProjection",
                new Linear(required(checkpointParameters, prefix + "self_attn.q_proj.weight"), null));
        keyProjection = registerModule("keyProjection",
                new Linear(required(checkpointParameters, prefix + "self_attn.k_proj.weight"), null));
        valueProjection = registerModule("valueProjection",
                new Linear(required(checkpointParameters, prefix + "self_attn.v_proj.weight"), null));
        queryNorm = registerModule("queryNorm",
                new RMSNorm(required(checkpointParameters, prefix + "self_attn.q_norm.weight"),
                        (float) talker.text().rmsNormEpsilon()));
        keyNorm = registerModule("keyNorm",
                new RMSNorm(required(checkpointParameters, prefix + "self_attn.k_norm.weight"),
                        (float) talker.text().rmsNormEpsilon()));
        rotaryEmbedding = registerModule("rotaryEmbedding",
                new RotaryEmbedding(computeBackend(), headDimension,
                        talker.text().maximumPositions(),
                        new RotaryEmbeddingConfig(headDimension,
                                (float) talker.text().ropeTheta(),
                                RotaryEmbeddingConfig.Pairing.NEOX_HALF_SPLIT,
                                RotaryEmbeddingConfig.Scaling.none())));
        attention = registerModule("attention",
                new GroupedQueryAttention(computeBackend(), queryHeads, keyValueHeads, headDimension));
        outputProjection = registerModule("outputProjection",
                new Linear(required(checkpointParameters, prefix + "self_attn.o_proj.weight"), null));
        postAttentionNorm = registerModule("postAttentionNorm",
                new RMSNorm(required(checkpointParameters, prefix + "post_attention_layernorm.weight"),
                        (float) talker.text().rmsNormEpsilon()));
        gateProjection = registerModule("gateProjection",
                new Linear(required(checkpointParameters, prefix + "mlp.gate_proj.weight"), null));
        upProjection = registerModule("upProjection",
                new Linear(required(checkpointParameters, prefix + "mlp.up_proj.weight"), null));
        downProjection = registerModule("downProjection",
                new Linear(required(checkpointParameters, prefix + "mlp.down_proj.weight"), null));
    }

    /**
     * Runs one decoder block on {@code [tokens, hiddenSize]} states.
     *
     * <p>The short-sequence code predictor re-prefills each residual-code
     * prediction context. Position IDs therefore start at zero for each
     * invocation; KV-cache and incremental decode state belong to a later
     * execution layer.</p>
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

        try (Tensor normalized = inputNorm.forward(hiddenStates);
             Tensor query = queryProjection.forward(normalized);
             Tensor key = keyProjection.forward(normalized);
             Tensor value = valueProjection.forward(normalized);
             Tensor queryHeadTensor = query.reshape(new long[]{1, tokens, this.queryHeads, headDimension}).transpose(1, 2);
             Tensor keyHeads = key.reshape(new long[]{1, tokens, keyValueHeads, headDimension}).transpose(1, 2);
             Tensor valueHeads = value.reshape(new long[]{1, tokens, keyValueHeads, headDimension}).transpose(1, 2);
             Tensor normalizedQuery = queryNorm.forward(queryHeadTensor);
             Tensor normalizedKey = keyNorm.forward(keyHeads);
             Tensor attended = attention.forward(
                     normalizedQuery, normalizedKey, valueHeads, null, true, rotaryEmbedding);
             Tensor mergedHeads = attended.transpose(1, 2);
             Tensor merged = mergedHeads.reshape(new long[]{tokens, queryWidth});
             Tensor projected = outputProjection.forward(merged);
             Tensor afterAttention = hiddenStates.add(projected);
             Tensor normalizedFeedForward = postAttentionNorm.forward(afterAttention);
             Tensor gate = gateProjection.forward(normalizedFeedForward);
             Tensor activatedGate = gate.silu();
             Tensor up = upProjection.forward(normalizedFeedForward);
             Tensor gated = activatedGate.mul(up);
             Tensor down = downProjection.forward(gated)) {
            return afterAttention.add(down);
        }
    }

    private static ComputeBackend backendOf(
            Qwen3OmniMoeConfig.TalkerConfig talker, int layerIndex,
            Map<String, Tensor> parameters) {
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(parameters, "checkpointParameters");
        if (layerIndex < 0 || layerIndex >= talker.codePredictor().layers()) {
            throw new IllegalArgumentException("layerIndex is outside configured code-predictor layers");
        }
        String key = "code_predictor.model.layers." + layerIndex + ".input_layernorm.weight";
        return Objects.requireNonNull(parameters.get(key), "Missing checkpoint parameter: " + key).backend();
    }

    private static Tensor required(Map<String, Tensor> parameters, String name) {
        return Objects.requireNonNull(parameters.get(name), "Missing checkpoint parameter: " + name);
    }

    private static void validateParameterShapes(
            Map<String, Tensor> parameters, String prefix, ComputeBackend backend,
            int hidden, int queryWidth, int keyValueWidth, int headDimension, int intermediate) {
        requireShape(parameters, prefix + "input_layernorm.weight", backend, hidden);
        requireShape(parameters, prefix + "self_attn.q_proj.weight", backend, queryWidth, hidden);
        requireShape(parameters, prefix + "self_attn.k_proj.weight", backend, keyValueWidth, hidden);
        requireShape(parameters, prefix + "self_attn.v_proj.weight", backend, keyValueWidth, hidden);
        requireShape(parameters, prefix + "self_attn.q_norm.weight", backend, headDimension);
        requireShape(parameters, prefix + "self_attn.k_norm.weight", backend, headDimension);
        requireShape(parameters, prefix + "self_attn.o_proj.weight", backend, hidden, queryWidth);
        requireShape(parameters, prefix + "post_attention_layernorm.weight", backend, hidden);
        requireShape(parameters, prefix + "mlp.gate_proj.weight", backend, intermediate, hidden);
        requireShape(parameters, prefix + "mlp.up_proj.weight", backend, intermediate, hidden);
        requireShape(parameters, prefix + "mlp.down_proj.weight", backend, hidden, intermediate);
    }

    private static void requireShape(
            Map<String, Tensor> parameters, String name, ComputeBackend backend, long... dimensions) {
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
