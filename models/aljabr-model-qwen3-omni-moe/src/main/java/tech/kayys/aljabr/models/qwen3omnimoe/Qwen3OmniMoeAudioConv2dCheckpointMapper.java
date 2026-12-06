package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

/**
 * Storage-neutral checkpoint schema for the Qwen3-Omni acoustic Conv2D stem.
 *
 * <p>Only the seven tensors consumed by the convolution stem and conv_out
 * projection are described here. Transformer encoder layers and output
 * projection tensors belong to separate model components.</p>
 */
public final class Qwen3OmniMoeAudioConv2dCheckpointMapper {
    public static final String CHECKPOINT_PREFIX = "thinker.audio_tower.";
    private static final Set<String> SUPPORTED_DTYPES = Set.of("F32", "F16", "BF16");

    public Map<String, TensorSpec> expectedTensors(Qwen3OmniMoeConfig.AudioEncoderConfig config) {
        Objects.requireNonNull(config, "config");
        Map<String, TensorSpec> expected = new LinkedHashMap<>();
        int channels = config.downsampleHiddenSize();
        int projectionInput = Math.multiplyExact(channels, downsample(config.melBins()));
        add(expected, "conv2d1.weight", "audio.conv1.weight", channels, 1, 3, 3);
        add(expected, "conv2d1.bias", "audio.conv1.bias", channels);
        add(expected, "conv2d2.weight", "audio.conv2.weight", channels, channels, 3, 3);
        add(expected, "conv2d2.bias", "audio.conv2.bias", channels);
        add(expected, "conv2d3.weight", "audio.conv3.weight", channels, channels, 3, 3);
        add(expected, "conv2d3.bias", "audio.conv3.bias", channels);
        add(expected, "conv_out.weight", "audio.projection.weight",
                config.modelDimension(), projectionInput);
        return Map.copyOf(expected);
    }

    /**
     * Validates the Conv2D stem tensors in a full audio-tower metadata map.
     * Other audio-tower tensors (for example transformer layers) are ignored
     * because they are owned by separate checkpoint components.
     */
    public CheckpointMapping mapMetadata(Qwen3OmniMoeConfig.AudioEncoderConfig config,
            Map<String, TensorMetadata> metadata) {
        Objects.requireNonNull(metadata, "metadata");
        Map<String, TensorSpec> expected = expectedTensors(config);
        Map<String, String> bindings = new LinkedHashMap<>();
        Set<String> missing = new TreeSet<>(expected.keySet());
        Set<String> unexpectedStem = new TreeSet<>();

        for (Map.Entry<String, TensorMetadata> entry : metadata.entrySet()) {
            String name = Objects.requireNonNull(entry.getKey(), "checkpoint tensor name");
            if (!name.startsWith(CHECKPOINT_PREFIX)) continue;
            String suffix = name.substring(CHECKPOINT_PREFIX.length());
            TensorSpec spec = expected.get(name);
            if (spec == null) {
                if (suffix.startsWith("conv2d") || suffix.startsWith("conv_out")) {
                    unexpectedStem.add(name);
                }
                continue;
            }
            TensorMetadata tensor = Objects.requireNonNull(entry.getValue(), "tensor metadata");
            if (!spec.matchesShape(tensor.shape())) {
                throw new IllegalArgumentException("Qwen3-Omni audio tensor '" + name
                        + "' must have shape " + spec.shapeDescription()
                        + ", got " + tensor.shapeDescription());
            }
            if (!SUPPORTED_DTYPES.contains(tensor.dtype())) {
                throw new IllegalArgumentException("Qwen3-Omni audio tensor '" + name
                        + "' uses unsupported dtype '" + tensor.dtype() + "'");
            }
            missing.remove(name);
            bindings.put(name, spec.parameterName());
        }

        if (!missing.isEmpty() || !unexpectedStem.isEmpty()) {
            throw new IllegalArgumentException("Qwen3-Omni audio Conv2D checkpoint mismatch: missing="
                    + missing + ", unexpected=" + unexpectedStem);
        }
        return new CheckpointMapping(bindings, expected.size());
    }

    private static void add(Map<String, TensorSpec> expected, String suffix,
            String parameterName, int... shape) {
        String checkpointName = CHECKPOINT_PREFIX + suffix;
        if (expected.put(checkpointName, new TensorSpec(parameterName, shape)) != null) {
            throw new IllegalStateException("duplicate Qwen3-Omni audio tensor " + checkpointName);
        }
    }

    private static int downsample(int dimension) {
        int result = dimension;
        for (int stage = 0; stage < 3; stage++) result = (result + 1) / 2;
        return result;
    }

    public record TensorSpec(String parameterName, int[] shape) {
        public TensorSpec {
            if (parameterName == null || parameterName.isBlank()) {
                throw new IllegalArgumentException("parameterName must not be blank");
            }
            shape = Objects.requireNonNull(shape, "shape").clone();
            for (int dimension : shape) {
                if (dimension <= 0) throw new IllegalArgumentException("tensor dimensions must be positive");
            }
        }
        @Override public int[] shape() { return shape.clone(); }
        public boolean matchesShape(long[] actual) {
            if (actual == null || actual.length != shape.length) return false;
            for (int axis = 0; axis < shape.length; axis++) {
                if (actual[axis] != shape[axis]) return false;
            }
            return true;
        }
        public String shapeDescription() { return java.util.Arrays.toString(shape); }
    }

    public record TensorMetadata(String dtype, long[] shape) {
        public TensorMetadata {
            if (dtype == null || dtype.isBlank()) throw new IllegalArgumentException("dtype must not be blank");
            dtype = dtype.toUpperCase(java.util.Locale.ROOT);
            shape = Objects.requireNonNull(shape, "shape").clone();
        }
        @Override public long[] shape() { return shape.clone(); }
        public String shapeDescription() { return java.util.Arrays.toString(shape); }
    }

    public record CheckpointMapping(Map<String, String> parameterBindings, int expectedTensorCount) {
        public CheckpointMapping {
            parameterBindings = Map.copyOf(Objects.requireNonNull(parameterBindings, "parameterBindings"));
            if (expectedTensorCount <= 0 || parameterBindings.size() != expectedTensorCount) {
                throw new IllegalArgumentException("Qwen3-Omni audio Conv2D checkpoint is incomplete");
            }
        }
    }
}
