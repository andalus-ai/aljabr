package tech.kayys.aljabr.models.diffusion.stable;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Maps one Diffusers ResnetBlock2D checkpoint namespace to Aljabr's
 * {@code ResnetBlock2D} state names.
 *
 * <p>This mapper covers the additive-timestep ResNet variant used by common
 * Stable Diffusion UNets. It does not map scale/shift (AdaGN) variants,
 * alternate convolution kernels, or storage formats. The caller supplies
 * decoded, format-neutral tensors; file decoding remains the responsibility
 * of the checkpoint format adapter.</p>
 */
public final class StableDiffusionResnetBlockCheckpointMapper {

    private static final String[] LINEAR_PARAMETERS = {"weight", "bias"};

    /**
     * Maps the required tensors below {@code sourcePrefix}.
     *
     * @return immutable destination-keyed tensor map in deterministic order
     */
    public Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> map(
            Config config,
            String sourcePrefix,
            Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> checkpointTensors) {
        Objects.requireNonNull(config, "config must not be null");
        Objects.requireNonNull(checkpointTensors, "checkpointTensors must not be null");
        String prefix = normalizePrefix(sourcePrefix);
        Map<String, String> bindings = parameterBindings(config);
        Map<String, int[]> expectedShapes = expectedTensorShapes(config);
        validateTensorNames(config, prefix, checkpointTensors.keySet());

        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> mapped =
                new LinkedHashMap<>();
        for (Map.Entry<String, String> binding : bindings.entrySet()) {
            String sourceName = prefix + binding.getKey();
            var tensor = Objects.requireNonNull(checkpointTensors.get(sourceName),
                    "checkpoint tensor must not be null: " + sourceName);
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

    /** Validates all required names while allowing unrelated UNet tensors. */
    public void validateTensorNames(Config config, String sourcePrefix, Set<String> tensorNames) {
        Objects.requireNonNull(config, "config must not be null");
        Objects.requireNonNull(tensorNames, "tensorNames must not be null");
        String prefix = normalizePrefix(sourcePrefix);
        for (String suffix : parameterBindings(config).keySet()) {
            String required = prefix + suffix;
            if (!tensorNames.contains(required)) {
                throw new IllegalArgumentException(
                        "Missing required Stable Diffusion ResNet tensor: " + required);
            }
        }
    }

    /** Diffusers suffix to Aljabr module state-name bindings. */
    public Map<String, String> parameterBindings(Config config) {
        Objects.requireNonNull(config, "config must not be null");
        Map<String, String> bindings = new LinkedHashMap<>();
        bindNorm(bindings, "norm1.", "norm1.");
        bindConv(bindings, "conv1.", "conv1.");
        bindLinear(bindings, "time_emb_proj.", "time_emb_proj.");
        bindNorm(bindings, "norm2.", "norm2.");
        bindConv(bindings, "conv2.", "conv2.");
        if (config.hasShortcut()) {
            bindConv(bindings, "conv_shortcut.", "conv_shortcut.");
        }
        return Collections.unmodifiableMap(bindings);
    }

    /** Expected source tensor shapes keyed by Diffusers suffix. */
    public Map<String, int[]> expectedTensorShapes(Config config) {
        Objects.requireNonNull(config, "config must not be null");
        Map<String, int[]> shapes = new LinkedHashMap<>();
        addNorm(shapes, "norm1.", config.inChannels());
        addConv(shapes, "conv1.", config.outChannels(), config.inChannels(), 3);
        addLinear(shapes, "time_emb_proj.", config.outChannels(), config.timeEmbeddingChannels());
        addNorm(shapes, "norm2.", config.outChannels());
        addConv(shapes, "conv2.", config.outChannels(), config.outChannels(), 3);
        if (config.hasShortcut()) {
            addConv(shapes, "conv_shortcut.", config.outChannels(), config.inChannels(), 1);
        }
        Map<String, int[]> defensive = new LinkedHashMap<>();
        shapes.forEach((name, shape) -> defensive.put(name, shape.clone()));
        return Collections.unmodifiableMap(defensive);
    }

    private static void addNorm(Map<String, int[]> shapes, String prefix, int channels) {
        shapes.put(prefix + "weight", new int[] {channels});
        shapes.put(prefix + "bias", new int[] {channels});
    }

    private static void addLinear(Map<String, int[]> shapes, String prefix, int output, int input) {
        shapes.put(prefix + "weight", new int[] {output, input});
        shapes.put(prefix + "bias", new int[] {output});
    }

    private static void addConv(
            Map<String, int[]> shapes, String prefix, int output, int input, int kernel) {
        shapes.put(prefix + "weight", new int[] {output, input, kernel, kernel});
        shapes.put(prefix + "bias", new int[] {output});
    }

    private static void bindNorm(Map<String, String> bindings, String source, String target) {
        bindParameters(bindings, source, target);
    }

    private static void bindLinear(Map<String, String> bindings, String source, String target) {
        bindParameters(bindings, source, target);
    }

    private static void bindConv(Map<String, String> bindings, String source, String target) {
        bindParameters(bindings, source, target);
    }

    private static void bindParameters(Map<String, String> bindings, String source, String target) {
        for (String parameter : LINEAR_PARAMETERS) {
            bindings.put(source + parameter, target + parameter);
        }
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

    /** Explicit dimensions and shortcut policy for one additive-time ResNet block. */
    public record Config(
            int inChannels,
            int outChannels,
            int timeEmbeddingChannels,
            boolean hasShortcut) {
        public Config {
            if (inChannels <= 0 || outChannels <= 0 || timeEmbeddingChannels <= 0) {
                throw new IllegalArgumentException("ResNet dimensions must be positive");
            }
            if (inChannels % 32 != 0 || outChannels % 32 != 0) {
                throw new IllegalArgumentException("ResNet channels must be divisible by 32 for Aljabr GroupNorm");
            }
        }

        /** Standard Aljabr ResnetBlock2D layout, including shortcut iff widths differ. */
        public static Config standard(int inChannels, int outChannels, int timeEmbeddingChannels) {
            return new Config(inChannels, outChannels, timeEmbeddingChannels, inChannels != outChannels);
        }
    }
}
