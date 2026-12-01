package tech.kayys.aljabr.models.diffusion.stable;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Maps one Diffusers-style BasicTransformerBlock checkpoint namespace to
 * Aljabr's reusable {@code BasicTransformerBlock} state names.
 *
 * <p>The mapper is format-independent: callers provide names, shapes and
 * decoded tensor payloads. Safetensors, PyTorch conversion and other storage
 * adapters remain outside this class.</p>
 *
 * <p>Pass the namespace prefix for the block, for example
 * {@code down_blocks.1.attentions.0.transformer_blocks.0.}. An empty prefix
 * maps a standalone block. Unrelated keys in a larger checkpoint are ignored;
 * every parameter required by this block must be present and shape-compatible.</p>
 */
public final class StableDiffusionTransformerCheckpointMapper {

    private static final int FEED_FORWARD_MULTIPLIER = 4;

    /**
     * Maps source tensors to destination module state names.
     *
     * @return immutable map keyed by Aljabr state-dictionary names
     */
    public Map<String, CheckpointTensor> map(
            StableDiffusionTransformerConfig config,
            String sourcePrefix,
            Map<String, CheckpointTensor> checkpointTensors) {
        Objects.requireNonNull(config, "config must not be null");
        Objects.requireNonNull(checkpointTensors, "checkpointTensors must not be null");
        String prefix = normalizePrefix(sourcePrefix);
        Map<String, String> bindings = parameterBindings();
        Map<String, int[]> expectedShapes = expectedTensorShapes(config);
        validateTensorNames(prefix, checkpointTensors.keySet());

        Map<String, CheckpointTensor> mapped = new LinkedHashMap<>();
        for (Map.Entry<String, String> binding : bindings.entrySet()) {
            String sourceName = prefix + binding.getKey();
            CheckpointTensor tensor = Objects.requireNonNull(
                    checkpointTensors.get(sourceName), "checkpoint tensor must not be null: " + sourceName);
            int[] expected = expectedShapes.get(binding.getKey());
            if (!java.util.Arrays.equals(expected, tensor.shape())) {
                throw new IllegalArgumentException(sourceName + " expected shape "
                        + java.util.Arrays.toString(expected) + " but was "
                        + java.util.Arrays.toString(tensor.shape()));
            }
            mapped.put(binding.getValue(), tensor);
        }
        return Collections.unmodifiableMap(mapped);
    }

    /**
     * Checks that every required tensor name exists, without requiring payload
     * decoding. Extra names are allowed because the input normally belongs to
     * a larger UNet checkpoint.
     */
    public void validateTensorNames(String sourcePrefix, Set<String> tensorNames) {
        Objects.requireNonNull(tensorNames, "tensorNames must not be null");
        String prefix = normalizePrefix(sourcePrefix);
        for (String suffix : parameterBindings().keySet()) {
            String required = prefix + suffix;
            if (!tensorNames.contains(required)) {
                throw new IllegalArgumentException(
                        "Missing required Stable Diffusion transformer tensor: " + required);
            }
        }
    }

    /** Diffusers source suffixes mapped to BasicTransformerBlock state names. */
    public Map<String, String> parameterBindings() {
        Map<String, String> bindings = new LinkedHashMap<>();
        bindNorm(bindings, "norm1.", "norm1.");
        bindAttention(bindings, "attn1.", "attn1.");
        bindNorm(bindings, "norm2.", "norm2.");
        bindAttention(bindings, "attn2.", "attn2.");
        bindNorm(bindings, "norm3.", "norm3.");
        bindLinear(bindings, "ff.net.0.proj.", "ff_net_primary.projection.");
        bindLinear(bindings, "ff.net.2.", "ff_net_secondary.");
        return Collections.unmodifiableMap(bindings);
    }

    /** Expected source tensor shapes keyed by Diffusers checkpoint suffix. */
    public Map<String, int[]> expectedTensorShapes(StableDiffusionTransformerConfig config) {
        Objects.requireNonNull(config, "config must not be null");
        int inner = config.innerDim();
        int context = config.contextDim();
        int feedForward = Math.multiplyExact(inner, FEED_FORWARD_MULTIPLIER);
        Map<String, int[]> shapes = new LinkedHashMap<>();

        addNorm(shapes, "norm1.", inner);
        addAttention(shapes, "attn1.", inner, inner, inner);
        addNorm(shapes, "norm2.", inner);
        addAttention(shapes, "attn2.", inner, context, inner);
        addNorm(shapes, "norm3.", inner);
        addLinearShapes(shapes, "ff.net.0.proj.", Math.multiplyExact(feedForward, 2), inner);
        addLinearShapes(shapes, "ff.net.2.", inner, feedForward);

        Map<String, int[]> defensive = new LinkedHashMap<>();
        shapes.forEach((name, shape) -> defensive.put(name, shape.clone()));
        return Collections.unmodifiableMap(defensive);
    }

    private static void addAttention(
            Map<String, int[]> shapes, String prefix, int queryDim, int contextDim, int outputDim) {
        addLinearShapes(shapes, prefix + "to_q.", queryDim, queryDim);
        addLinearShapes(shapes, prefix + "to_k.", queryDim, contextDim);
        addLinearShapes(shapes, prefix + "to_v.", queryDim, contextDim);
        addLinearShapes(shapes, prefix + "to_out.0.", outputDim, queryDim);
    }

    private static void addNorm(Map<String, int[]> shapes, String prefix, int dimension) {
        shapes.put(prefix + "weight", new int[] {dimension});
        shapes.put(prefix + "bias", new int[] {dimension});
    }

    private static void addLinearShapes(
            Map<String, int[]> shapes, String prefix, int output, int input) {
        shapes.put(prefix + "weight", new int[] {output, input});
        shapes.put(prefix + "bias", new int[] {output});
    }

    private static void bindAttention(Map<String, String> bindings, String source, String target) {
        bindLinear(bindings, source + "to_q.", target + "query.");
        bindLinear(bindings, source + "to_k.", target + "key.");
        bindLinear(bindings, source + "to_v.", target + "value.");
        bindLinear(bindings, source + "to_out.0.", target + "output.");
    }

    private static void bindNorm(Map<String, String> bindings, String source, String target) {
        bindings.put(source + "weight", target + "weight");
        bindings.put(source + "bias", target + "bias");
    }

    private static void bindLinear(Map<String, String> bindings, String source, String target) {
        bindings.put(source + "weight", target + "weight");
        bindings.put(source + "bias", target + "bias");
    }

    private static String normalizePrefix(String prefix) {
        if (prefix == null || prefix.isEmpty()) {
            return "";
        }
        if (prefix.isBlank()) {
            throw new IllegalArgumentException("sourcePrefix must not be blank");
        }
        return prefix.endsWith(".") ? prefix : prefix + ".";
    }

    /**
     * Small format-neutral tensor descriptor used by model checkpoint mappers.
     * Payload and shape are defensively copied to keep mapping results stable.
     */
    public static final class CheckpointTensor {
        private final int[] shape;
        private final float[] values;

        public CheckpointTensor(int[] shape, float[] values) {
            this.shape = Objects.requireNonNull(shape, "shape must not be null").clone();
            this.values = Objects.requireNonNull(values, "values must not be null").clone();
            long elements = 1;
            for (int dimension : this.shape) {
                if (dimension <= 0) {
                    throw new IllegalArgumentException("checkpoint dimensions must be positive");
                }
                elements = Math.multiplyExact(elements, dimension);
            }
            if (elements != this.values.length) {
                throw new IllegalArgumentException("checkpoint shape does not match payload length");
            }
            for (float value : this.values) {
                if (!Float.isFinite(value)) {
                    throw new IllegalArgumentException("checkpoint values must be finite");
                }
            }
        }

        public int[] shape() {
            return shape.clone();
        }

        public float[] values() {
            return values.clone();
        }
    }
}
