package tech.kayys.aljabr.models.qwen3asr;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

/**
 * Storage-neutral schema and validator for the Hugging Face Qwen3-ASR audio
 * tower checkpoint. It describes parameter names and shapes; storage adapters
 * are responsible for opening and retaining the actual tensor payloads.
 *
 * <p>Only the audio tower is mapped here. Text decoder tensors deliberately
 * remain outside this capability so the acoustic encoder can be loaded and
 * tested independently.</p>
 */
public final class Qwen3AsrAudioCheckpointMapper {
    public static final String CHECKPOINT_PREFIX = "thinker.audio_tower.";
    private static final Set<String> SUPPORTED_DTYPES = Set.of("F32", "F16", "BF16");

    public Map<String, TensorSpec> expectedTensors(Qwen3AsrConfig.AudioEncoderConfig config) {
        Objects.requireNonNull(config, "config");
        Map<String, TensorSpec> expected = new LinkedHashMap<>();
        int hidden = config.modelDimension();
        int intermediate = config.feedForwardDimension();
        int channels = config.downsampleHiddenSize();
        int frequency = downsample(config.numMelBins());
        int convProjectionWidth = Math.multiplyExact(channels, frequency);

        add(expected, "conv2d1.weight", "subsampler.conv1.weight", channels, 1, 3, 3);
        add(expected, "conv2d1.bias", "subsampler.conv1.bias", channels);
        add(expected, "conv2d2.weight", "subsampler.conv2.weight", channels, channels, 3, 3);
        add(expected, "conv2d2.bias", "subsampler.conv2.bias", channels);
        add(expected, "conv2d3.weight", "subsampler.conv3.weight", channels, channels, 3, 3);
        add(expected, "conv2d3.bias", "subsampler.conv3.bias", channels);
        add(expected, "conv_out.weight", "subsampler.projection.weight", hidden, convProjectionWidth);

        for (int layer = 0; layer < config.layers(); layer++) {
            String checkpoint = "layers." + layer + ".";
            String parameter = "encoder.layers." + layer + ".";
            addLinear(expected, checkpoint + "self_attn.q_proj.", parameter + "attention.query", hidden, hidden);
            addLinear(expected, checkpoint + "self_attn.k_proj.", parameter + "attention.key", hidden, hidden);
            addLinear(expected, checkpoint + "self_attn.v_proj.", parameter + "attention.value", hidden, hidden);
            addLinear(expected, checkpoint + "self_attn.out_proj.", parameter + "attention.output", hidden, hidden);
            addNorm(expected, checkpoint + "self_attn_layer_norm.", parameter + "attention_norm", hidden);
            addLinear(expected, checkpoint + "fc1.", parameter + "feed_forward.input", intermediate, hidden);
            addLinear(expected, checkpoint + "fc2.", parameter + "feed_forward.output", hidden, intermediate);
            addNorm(expected, checkpoint + "final_layer_norm.", parameter + "feed_forward_norm", hidden);
        }

        addNorm(expected, "ln_post.", "output_head.post_norm", hidden);
        addLinear(expected, "proj1.", "output_head.projection1", hidden, hidden);
        addLinear(expected, "proj2.", "output_head.projection2", config.outputDimension(), hidden);
        return Map.copyOf(expected);
    }

    /**
     * Validates all audio-tower metadata in a complete checkpoint metadata map.
     * Non-audio tensors (including the text backbone) are ignored.
     */
    public CheckpointMapping mapMetadata(
            Qwen3AsrConfig.AudioEncoderConfig config,
            Map<String, TensorMetadata> checkpointMetadata) {
        Objects.requireNonNull(checkpointMetadata, "checkpointMetadata");
        Map<String, TensorSpec> expected = expectedTensors(config);
        Map<String, String> bindings = new LinkedHashMap<>();
        Set<String> missing = new TreeSet<>(expected.keySet());
        Set<String> unexpected = new TreeSet<>();
        int audioTensorCount = 0;

        for (Map.Entry<String, TensorMetadata> entry : checkpointMetadata.entrySet()) {
            String name = Objects.requireNonNull(entry.getKey(), "checkpoint tensor name");
            if (!name.startsWith(CHECKPOINT_PREFIX)) continue;
            audioTensorCount++;
            TensorMetadata metadata = Objects.requireNonNull(entry.getValue(), "checkpoint tensor metadata");
            TensorSpec spec = expected.get(name);
            if (spec == null) {
                unexpected.add(name);
                continue;
            }
            if (!spec.matchesShape(metadata.shape())) {
                throw new IllegalArgumentException("Qwen3-ASR tensor '" + name + "' must have shape "
                        + spec.shapeDescription() + ", got " + metadata.shapeDescription());
            }
            if (!SUPPORTED_DTYPES.contains(metadata.dtype())) {
                throw new IllegalArgumentException("Qwen3-ASR tensor '" + name + "' uses unsupported dtype '"
                        + metadata.dtype() + "'; supported: " + SUPPORTED_DTYPES);
            }
            missing.remove(name);
            bindings.put(name, spec.parameterName());
        }

        if (!missing.isEmpty() || !unexpected.isEmpty()) {
            throw new IllegalArgumentException("Qwen3-ASR audio checkpoint mismatch: missing="
                    + missing + ", unexpected=" + unexpected);
        }
        if (bindings.size() != expected.size()) {
            throw new IllegalArgumentException("Qwen3-ASR audio checkpoint is incomplete: expected "
                    + expected.size() + " tensors, found " + bindings.size());
        }
        return new CheckpointMapping(bindings, expected.size(), audioTensorCount);
    }

    private static void addNorm(Map<String, TensorSpec> specs, String checkpointPrefix,
            String parameterPrefix, int width) {
        add(specs, checkpointPrefix + "weight", parameterPrefix + ".scale", width);
        add(specs, checkpointPrefix + "bias", parameterPrefix + ".bias", width);
    }

    private static void addLinear(Map<String, TensorSpec> specs, String checkpointPrefix,
            String parameterPrefix, int output, int input) {
        add(specs, checkpointPrefix + "weight", parameterPrefix + ".weight", output, input);
        add(specs, checkpointPrefix + "bias", parameterPrefix + ".bias", output);
    }

    private static void add(Map<String, TensorSpec> specs, String suffix,
            String parameterName, int... shape) {
        String checkpointName = CHECKPOINT_PREFIX + suffix;
        if (specs.put(checkpointName, new TensorSpec(parameterName, shape)) != null) {
            throw new IllegalStateException("duplicate Qwen3-ASR checkpoint tensor " + checkpointName);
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
            for (int i = 0; i < shape.length; i++) if (actual[i] != shape[i]) return false;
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

    public record CheckpointMapping(Map<String, String> parameterBindings,
            int expectedTensorCount, int checkpointTensorCount) {
        public CheckpointMapping {
            parameterBindings = Map.copyOf(Objects.requireNonNull(parameterBindings, "parameterBindings"));
            if (expectedTensorCount <= 0 || checkpointTensorCount < expectedTensorCount) {
                throw new IllegalArgumentException("invalid Qwen3-ASR checkpoint tensor counts");
            }
        }
    }
}
