package tech.kayys.aljabr.models.qwen.decoder;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.GroupedQueryAttention;
import tech.kayys.aljabr.core.nn.RotaryEmbedding;
import tech.kayys.aljabr.core.nn.RotaryEmbeddingConfig;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOwnership;

/**
 * Shared tensor-backed Qwen3 decoder block.
 *
 * <p>Implements pre-norm causal GQA with per-head Q/K RMS normalization,
 * split-half RoPE, residual connections, and the gated SiLU feed-forward
 * network. The layer accepts storage-neutral Aljabr parameter names, so
 * checkpoint formats remain the responsibility of adapters.</p>
 *
 * <p>Construction retains each supplied tensor's storage without copying.
 * The layer owns those retained handles and releases them on close; callers
 * retain ownership of the supplied tensors.</p>
 *
 * <p>This block evaluates a complete visible key/value prefix supplied to the
 * attention backend. Request-scoped KV-cache admission and commit are
 * deliberately handled by the model execution layer, not by this block.</p>
 */
public final class Qwen3DecoderLayer implements AutoCloseable {

    private static final String INPUT_NORM = "attention_norm.scale";
    private static final String QUERY = "attention.query.weight";
    private static final String KEY = "attention.key.weight";
    private static final String VALUE = "attention.value.weight";
    private static final String OUTPUT = "attention.output.weight";
    private static final String QUERY_NORM = "attention.query_norm.scale";
    private static final String KEY_NORM = "attention.key_norm.scale";
    private static final String FEED_FORWARD_NORM = "feed_forward_norm.scale";
    private static final String GATE = "feed_forward.gate.weight";
    private static final String UP = "feed_forward.up.weight";
    private static final String DOWN = "feed_forward.down.weight";

    private final Config config;
    private final ComputeBackend backend;
    private final Map<String, Tensor> weights;
    private final GroupedQueryAttention attention;
    private final RotaryEmbedding rotaryEmbedding;
    private final AtomicBoolean closed = new AtomicBoolean();

    /**
     * Accepts a layer-local parameter map using the names in this class's
     * storage-neutral parameter contract.
     */
    public Qwen3DecoderLayer(Config config, Map<String, Tensor> parameters) {
        this(config, parameters, false);
    }

    /**
     * Accepts the full model parameter map produced by the Qwen3 text
     * checkpoint mapper and selects one layer by zero-based index.
     */
    public Qwen3DecoderLayer(Config config, Map<String, Tensor> modelParameters, int layerIndex) {
        this(config, parametersForLayer(config, modelParameters, layerIndex), false);
    }

    private Qwen3DecoderLayer(Config config, Map<String, Tensor> parameters, boolean ignored) {
        this.config = Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        this.backend = requireBackend(parameters);
        Map<String, int[]> expected = expectedShapes(config);
        Map<String, Tensor> retained = new LinkedHashMap<>();
        try {
            for (Map.Entry<String, int[]> entry : expected.entrySet()) {
                Tensor source = Objects.requireNonNull(parameters.get(entry.getKey()),
                        "missing Qwen3 decoder parameter: " + entry.getKey());
                validateTensor(entry.getKey(), source, entry.getValue(), backend);
                retained.put(entry.getKey(), TensorOwnership.retain(source));
            }
            this.weights = Map.copyOf(retained);
            this.attention = new GroupedQueryAttention(backend, config.queryHeads(),
                    config.keyValueHeads(), config.headDimension());
            this.rotaryEmbedding = new RotaryEmbedding(backend, config.headDimension(),
                    config.maxPositionEmbeddings(), new RotaryEmbeddingConfig(
                            config.headDimension(), config.ropeTheta(),
                            RotaryEmbeddingConfig.Pairing.NEOX_HALF_SPLIT,
                            RotaryEmbeddingConfig.Scaling.none()));
        } catch (RuntimeException | Error failure) {
            retained.values().forEach(Tensor::release);
            throw failure;
        }
    }

    /**
     * Runs one causal decoder block.
     *
     * @param hiddenStates input and output shape [batch, sequence, hiddenSize]
     * @param positionIds batch-major positions [batch * sequence]; positions
     *        may be non-contiguous for packed or cached decoding
     * @return newly owned hidden states
     */
    public Tensor forward(Tensor hiddenStates, long[] positionIds) {
        ensureOpen();
        validateInput(hiddenStates, positionIds);
        long batch = hiddenStates.shape().dim(0);
        long sequence = hiddenStates.shape().dim(1);
        long hidden = config.hiddenSize();

        try (Tensor normalized = hiddenStates.rmsNorm(weights.get(INPUT_NORM), config.rmsNormEpsilon());
             Tensor queryProjected = project(normalized, weights.get(QUERY), batch, sequence);
             Tensor keyProjected = project(normalized, weights.get(KEY), batch, sequence);
             Tensor valueProjected = project(normalized, weights.get(VALUE), batch, sequence);
             Tensor queryHeads = toHeads(queryProjected, batch, sequence, config.queryHeads());
             Tensor keyHeads = toHeads(keyProjected, batch, sequence, config.keyValueHeads());
             Tensor valueHeads = toHeads(valueProjected, batch, sequence, config.keyValueHeads());
             Tensor normalizedQuery = queryHeads.rmsNorm(weights.get(QUERY_NORM), config.rmsNormEpsilon());
             Tensor normalizedKey = keyHeads.rmsNorm(weights.get(KEY_NORM), config.rmsNormEpsilon());
             Tensor attended = attention.forward(normalizedQuery, normalizedKey, valueHeads,
                     null, true, rotaryEmbedding, positionIds);
             Tensor merged = attended.transpose(1, 2).reshape(batch, sequence, hidden);
             Tensor attentionProjected = project(merged, weights.get(OUTPUT), batch, sequence);
             Tensor afterAttention = hiddenStates.add(attentionProjected);
             Tensor normalizedFeedForward = afterAttention.rmsNorm(
                     weights.get(FEED_FORWARD_NORM), config.rmsNormEpsilon());
             Tensor gate = project(normalizedFeedForward, weights.get(GATE), batch, sequence);
             Tensor up = project(normalizedFeedForward, weights.get(UP), batch, sequence);
             Tensor activatedGate = gate.silu();
             Tensor gated = activatedGate.mul(up);
             Tensor down = project(gated, weights.get(DOWN), batch, sequence)) {
            return afterAttention.add(down);
        }
    }

    private Tensor project(Tensor input, Tensor weight, long batch, long sequence) {
        Tensor flattened = input.reshape(Math.multiplyExact(batch, sequence), weight.shape().dim(1));
        Tensor transposedWeight = weight.transpose(0, 1);
        try (flattened; transposedWeight; Tensor projected = flattened.matmul(transposedWeight)) {
            return projected.reshape(batch, sequence, weight.shape().dim(0));
        }
    }

    private static Tensor toHeads(Tensor projected, long batch, long sequence, int heads) {
        Tensor shaped = projected.reshape(batch, sequence, heads,
                projected.shape().dim(2) / heads);
        try (shaped) {
            return shaped.transpose(1, 2);
        }
    }

    private void validateInput(Tensor input, long[] positionIds) {
        Objects.requireNonNull(input, "hiddenStates");
        Objects.requireNonNull(positionIds, "positionIds");
        if (input.backend() != backend) {
            throw new IllegalArgumentException("hiddenStates must use the decoder parameter backend");
        }
        if (input.shape().rank() != 3 || input.shape().dim(0) <= 0
                || input.shape().dim(1) <= 0 || input.shape().dim(2) != config.hiddenSize()) {
            throw new IllegalArgumentException("hiddenStates must have shape [batch, sequence, "
                    + config.hiddenSize() + "]");
        }
        long expectedPositions = Math.multiplyExact(input.shape().dim(0), input.shape().dim(1));
        if (positionIds.length != expectedPositions) {
            throw new IllegalArgumentException("positionIds length must equal batch * sequence");
        }
    }

    private static ComputeBackend requireBackend(Map<String, Tensor> parameters) {
        Tensor first = Objects.requireNonNull(parameters.get(INPUT_NORM),
                "missing Qwen3 decoder parameter: " + INPUT_NORM);
        return Objects.requireNonNull(first.backend(), "parameter backend");
    }

    private static void validateTensor(String name, Tensor tensor, int[] expected,
            ComputeBackend backend) {
        if (tensor.backend() != backend) {
            throw new IllegalArgumentException("parameter " + name + " uses a different backend");
        }
        if (tensor.shape().rank() != expected.length) {
            throw new IllegalArgumentException("parameter " + name + " must have shape "
                    + java.util.Arrays.toString(expected));
        }
        for (int i = 0; i < expected.length; i++) {
            if (tensor.shape().dim(i) != expected[i]) {
                throw new IllegalArgumentException("parameter " + name + " must have shape "
                        + java.util.Arrays.toString(expected));
            }
        }
    }

    private static Map<String, Tensor> parametersForLayer(
            Config config, Map<String, Tensor> modelParameters, int layerIndex) {
        Objects.requireNonNull(modelParameters, "modelParameters");
        if (layerIndex < 0) throw new IllegalArgumentException("layerIndex must be non-negative");
        String prefix = "text.layers." + layerIndex + ".";
        Map<String, Tensor> selected = new LinkedHashMap<>();
        for (String name : expectedShapes(config).keySet()) {
            Tensor tensor = modelParameters.get(prefix + name);
            if (tensor != null) selected.put(name, tensor);
        }
        return selected;
    }

    private static Map<String, int[]> expectedShapes(Config config) {
        int hidden = config.hiddenSize();
        int queryWidth = Math.multiplyExact(config.queryHeads(), config.headDimension());
        int kvWidth = Math.multiplyExact(config.keyValueHeads(), config.headDimension());
        int intermediate = config.intermediateSize();
        Map<String, int[]> shapes = new LinkedHashMap<>();
        shapes.put(INPUT_NORM, new int[] {hidden});
        shapes.put(QUERY, new int[] {queryWidth, hidden});
        shapes.put(KEY, new int[] {kvWidth, hidden});
        shapes.put(VALUE, new int[] {kvWidth, hidden});
        shapes.put(OUTPUT, new int[] {hidden, queryWidth});
        shapes.put(QUERY_NORM, new int[] {config.headDimension()});
        shapes.put(KEY_NORM, new int[] {config.headDimension()});
        shapes.put(FEED_FORWARD_NORM, new int[] {hidden});
        shapes.put(GATE, new int[] {intermediate, hidden});
        shapes.put(UP, new int[] {intermediate, hidden});
        shapes.put(DOWN, new int[] {hidden, intermediate});
        return shapes;
    }

    private void ensureOpen() {
        if (closed.get()) throw new IllegalStateException("Qwen3 decoder layer is closed");
    }

    public Config config() {
        return config;
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            rotaryEmbedding.close();
            attention.close();
            weights.values().forEach(Tensor::release);
        }
    }

    /** Immutable geometry and numerical policy for one Qwen3 decoder layer. */
    public record Config(int hiddenSize, int intermediateSize, int queryHeads,
            int keyValueHeads, int headDimension, int maxPositionEmbeddings,
            float rmsNormEpsilon, float ropeTheta) {
        public Config {
            if (hiddenSize <= 0 || intermediateSize <= 0 || queryHeads <= 0
                    || keyValueHeads <= 0 || headDimension <= 0 || maxPositionEmbeddings <= 0) {
                throw new IllegalArgumentException("Qwen3 decoder dimensions must be positive");
            }
            if (hiddenSize != Math.multiplyExact(queryHeads, headDimension)) {
                throw new IllegalArgumentException("hiddenSize must equal queryHeads * headDimension");
            }
            if (queryHeads % keyValueHeads != 0) {
                throw new IllegalArgumentException("queryHeads must be divisible by keyValueHeads");
            }
            if (!Float.isFinite(rmsNormEpsilon) || rmsNormEpsilon <= 0f) {
                throw new IllegalArgumentException("rmsNormEpsilon must be finite and positive");
            }
            if (!Float.isFinite(ropeTheta) || ropeTheta <= 1f) {
                throw new IllegalArgumentException("ropeTheta must be finite and greater than one");
            }
        }
    }
}
