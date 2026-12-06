package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

/**
 * Storage-neutral checkpoint schema for the Qwen3-Omni audio transformer
 * stack and final projection head.
 */
public final class Qwen3OmniMoeAudioTransformerCheckpointMapper {
    public static final String CHECKPOINT_PREFIX = "thinker.audio_tower.";
    private static final Set<String> SUPPORTED_DTYPES = Set.of("F32", "F16", "BF16");

    public Mapping mapMetadata(
            Qwen3OmniMoeConfig.AudioEncoderConfig config,
            Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> metadata) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(metadata, "metadata");
        Map<String, TensorSpec> expected = expectedTensors(config);
        Map<String, String> bindings = new LinkedHashMap<>();
        Set<String> missing = new TreeSet<>(expected.keySet());
        Set<String> unexpected = new TreeSet<>();

        for (Map.Entry<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> entry
                : metadata.entrySet()) {
            String checkpointName = Objects.requireNonNull(entry.getKey(), "checkpoint tensor name");
            if (!checkpointName.startsWith(CHECKPOINT_PREFIX)) continue;
            TensorSpec spec = expected.get(checkpointName);
            if (spec == null) {
                if (isTransformerOrOutputTensor(checkpointName.substring(CHECKPOINT_PREFIX.length()))) {
                    unexpected.add(checkpointName);
                }
                continue;
            }
            var tensor = Objects.requireNonNull(entry.getValue(), "tensor metadata");
            if (!spec.matchesShape(tensor.shape())) {
                throw new IllegalArgumentException("Qwen3-Omni audio tensor '" + checkpointName
                        + "' must have shape " + spec.shapeDescription()
                        + ", got " + tensor.shapeDescription());
            }
            if (!SUPPORTED_DTYPES.contains(tensor.dtype())) {
                throw new IllegalArgumentException("Qwen3-Omni audio tensor '" + checkpointName
                        + "' uses unsupported dtype '" + tensor.dtype() + "'");
            }
            missing.remove(checkpointName);
            bindings.put(checkpointName, spec.parameterName());
        }
        if (!missing.isEmpty() || !unexpected.isEmpty()) {
            throw new IllegalArgumentException("Qwen3-Omni audio transformer checkpoint mismatch: missing="
                    + missing + ", unexpected=" + unexpected);
        }
        return new Mapping(bindings, expected.size());
    }

    public Map<String, TensorSpec> expectedTensors(Qwen3OmniMoeConfig.AudioEncoderConfig config) {
        Objects.requireNonNull(config, "config");
        Map<String, TensorSpec> result = new LinkedHashMap<>();
        int hidden = config.modelDimension();
        int intermediate = config.feedForwardDimension();
        for (int layer = 0; layer < config.layers(); layer++) {
            String checkpoint = "layers." + layer + ".";
            String parameter = "audio.layers." + layer + ".";
            vector(result, checkpoint + "self_attn_layer_norm.weight", parameter + "attention_norm.weight", hidden);
            vector(result, checkpoint + "self_attn_layer_norm.bias", parameter + "attention_norm.bias", hidden);
            linear(result, checkpoint + "self_attn.q_proj", parameter + "attention.query", hidden, hidden);
            linear(result, checkpoint + "self_attn.k_proj", parameter + "attention.key", hidden, hidden);
            linear(result, checkpoint + "self_attn.v_proj", parameter + "attention.value", hidden, hidden);
            linear(result, checkpoint + "self_attn.out_proj", parameter + "attention.output", hidden, hidden);
            vector(result, checkpoint + "final_layer_norm.weight", parameter + "feed_forward_norm.weight", hidden);
            vector(result, checkpoint + "final_layer_norm.bias", parameter + "feed_forward_norm.bias", hidden);
            linear(result, checkpoint + "fc1", parameter + "feed_forward.input", intermediate, hidden);
            linear(result, checkpoint + "fc2", parameter + "feed_forward.output", hidden, intermediate);
        }
        vector(result, "ln_post.weight", "audio.output_norm.weight", hidden);
        vector(result, "ln_post.bias", "audio.output_norm.bias", hidden);
        linear(result, "proj1", "audio.projection1", hidden, hidden);
        linear(result, "proj2", "audio.projection2", config.outputDimension(), hidden);
        return Map.copyOf(result);
    }

    private static boolean isTransformerOrOutputTensor(String suffix) {
        return suffix.startsWith("layers.") || suffix.startsWith("ln_post.")
                || suffix.startsWith("proj1.") || suffix.startsWith("proj2.");
    }

    private void linear(Map<String, TensorSpec> result, String checkpoint, String parameter,
            int output, int input) {
        add(result, checkpoint + ".weight", parameter + ".weight", output, input);
        add(result, checkpoint + ".bias", parameter + ".bias", output);
    }

    private void vector(Map<String, TensorSpec> result, String checkpoint, String parameter, int width) {
        add(result, checkpoint, parameter, width);
    }

    private void add(Map<String, TensorSpec> result, String suffix, String parameter, int... shape) {
        String name = CHECKPOINT_PREFIX + suffix;
        if (result.put(name, new TensorSpec(parameter, shape)) != null) {
            throw new IllegalStateException("duplicate Qwen3-Omni audio checkpoint tensor " + name);
        }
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
            for (int axis = 0; axis < shape.length; axis++) if (actual[axis] != shape[axis]) return false;
            return true;
        }
        public String shapeDescription() { return java.util.Arrays.toString(shape); }
    }

    public record Mapping(Map<String, String> parameterBindings, int expectedTensorCount) {
        public Mapping {
            parameterBindings = Map.copyOf(Objects.requireNonNull(parameterBindings, "parameterBindings"));
            if (expectedTensorCount <= 0 || parameterBindings.size() != expectedTensorCount) {
                throw new IllegalArgumentException("Qwen3-Omni audio transformer checkpoint is incomplete");
            }
        }
    }
}
