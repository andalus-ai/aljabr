package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Validates the main Talker decoder checkpoint namespace.
 *
 * <p>The mapper describes the Qwen3-Omni Talker text stack: attention,
 * per-layer sparse experts and shared expert, final normalization, and the
 * codec embedding table. It does not load storage or execute the decoder.
 * The tied codec output projection is deliberately not a second parameter:
 * {@code codec_head.weight} aliases {@code model.codec_embedding.weight}.</p>
 */
public final class Qwen3OmniMoeTalkerCheckpointMapper {
    public static final String CHECKPOINT_PREFIX = "talker.";
    private static final String MODEL_PREFIX = "talker.model.";
    private static final Set<String> SUPPORTED_DTYPES = Set.of("F32", "F16", "BF16");

    public Mapping mapMetadata(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> metadata) {
        Objects.requireNonNull(metadata, "metadata");
        Map<String, TensorSpec> expected = expectedTensors(talker);
        Map<String, String> bindings = new LinkedHashMap<>();
        Set<String> missing = new TreeSet<>(expected.keySet());
        Set<String> unexpected = new TreeSet<>();

        for (Map.Entry<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> entry
                : metadata.entrySet()) {
            String name = Objects.requireNonNull(entry.getKey(), "checkpoint tensor name");
            if (!name.startsWith(MODEL_PREFIX)) continue;
            TensorSpec spec = expected.get(name);
            if (spec == null) {
                unexpected.add(name);
                continue;
            }
            var tensor = Objects.requireNonNull(entry.getValue(), "tensor metadata");
            if (!spec.matchesShape(tensor.shape())) {
                throw new IllegalArgumentException("Qwen3-Omni Talker tensor '" + name
                        + "' must have shape " + spec.shapeDescription()
                        + ", got " + tensor.shapeDescription());
            }
            if (!SUPPORTED_DTYPES.contains(tensor.dtype())) {
                throw new IllegalArgumentException("Qwen3-Omni Talker tensor '" + name
                        + "' uses unsupported dtype '" + tensor.dtype() + "'");
            }
            missing.remove(name);
            bindings.put(name, spec.parameterName());
        }
        if (!missing.isEmpty() || !unexpected.isEmpty()) {
            throw new IllegalArgumentException("Qwen3-Omni Talker checkpoint mismatch: missing="
                    + missing + ", unexpected=" + unexpected);
        }
        return new Mapping(bindings, expected.size());
    }

    /**
     * Binds already-decoded Talker tensors to model parameter names.
     * Returned values are borrowed references; successful module construction
     * is responsible for taking ownership. Other Talker namespaces, such as
     * {@code talker.code_predictor.*}, remain untouched.
     */
    public Map<String, Tensor> mapParameters(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Tensor> checkpointTensors) {
        Objects.requireNonNull(checkpointTensors, "checkpointTensors");
        Map<String, TensorSpec> expected = expectedTensors(talker);
        Map<String, Tensor> parameters = new LinkedHashMap<>();
        Set<String> missing = new TreeSet<>(expected.keySet());
        Set<String> unexpected = new TreeSet<>();

        for (Map.Entry<String, Tensor> entry : checkpointTensors.entrySet()) {
            String name = Objects.requireNonNull(entry.getKey(), "checkpoint tensor name");
            if (!name.startsWith(MODEL_PREFIX)) continue;
            TensorSpec spec = expected.get(name);
            if (spec == null) {
                unexpected.add(name);
                continue;
            }
            Tensor tensor = Objects.requireNonNull(entry.getValue(), "checkpoint tensor " + name);
            if (!spec.matchesShape(tensor.shape().dims())) {
                throw new IllegalArgumentException("Qwen3-Omni Talker tensor '" + name
                        + "' must have shape " + spec.shapeDescription() + ", got " + tensor.shape());
            }
            missing.remove(name);
            parameters.put(spec.parameterName(), tensor);
        }
        if (!missing.isEmpty() || !unexpected.isEmpty()) {
            throw new IllegalArgumentException("Qwen3-Omni Talker tensor binding mismatch: missing="
                    + missing + ", unexpected=" + unexpected);
        }
        return Map.copyOf(parameters);
    }

    public Map<String, TensorSpec> expectedTensors(Qwen3OmniMoeConfig.TalkerConfig talker) {
        Objects.requireNonNull(talker, "talker");
        Qwen3OmniMoeConfig.TextConfig config = talker.text();
        if (config.experts() <= 0 || config.expertsPerToken() <= 0) {
            throw new IllegalArgumentException("Talker sparse MoE requires configured experts and expertsPerToken");
        }
        int hidden = config.hiddenSize();
        int queryWidth = Math.multiplyExact(config.attentionHeads(), config.headDimension());
        int keyValueWidth = Math.multiplyExact(config.keyValueHeads(), config.headDimension());
        int experts = config.experts();
        int moeIntermediate = config.moeIntermediateSize();
        int sharedIntermediate = config.sharedExpertIntermediateSize();
        if (moeIntermediate <= 0 || sharedIntermediate <= 0) {
            throw new IllegalArgumentException("Talker MoE and shared-expert dimensions must be positive");
        }

        Map<String, TensorSpec> result = new LinkedHashMap<>();
        embedding(result, "model.codec_embedding.weight", "model.codec_embedding.weight",
                config.vocabularySize(), hidden);

        for (int layer = 0; layer < config.layers(); layer++) {
            String base = "model.layers." + layer + ".";
            vector(result, base + "input_layernorm.weight", base + "input_layernorm.weight", hidden);
            vector(result, base + "post_attention_layernorm.weight",
                    base + "post_attention_layernorm.weight", hidden);

            String attention = base + "self_attn.";
            linear(result, attention + "q_proj", attention + "q_proj", queryWidth, hidden);
            linear(result, attention + "k_proj", attention + "k_proj", keyValueWidth, hidden);
            linear(result, attention + "v_proj", attention + "v_proj", keyValueWidth, hidden);
            linear(result, attention + "o_proj", attention + "o_proj", hidden, queryWidth);
            vector(result, attention + "q_norm.weight", attention + "q_norm.weight",
                    config.headDimension());
            vector(result, attention + "k_norm.weight", attention + "k_norm.weight",
                    config.headDimension());

            String mlp = base + "mlp.";
            vector(result, mlp + "gate.weight", mlp + "gate.weight", experts, hidden);
            add(result, mlp + "experts.gate_up_proj", mlp + "experts.gate_up_proj",
                    experts, Math.multiplyExact(2, moeIntermediate), hidden);
            add(result, mlp + "experts.down_proj", mlp + "experts.down_proj",
                    experts, hidden, moeIntermediate);
            linear(result, mlp + "shared_expert.gate_proj",
                    mlp + "shared_expert.gate_proj", sharedIntermediate, hidden);
            linear(result, mlp + "shared_expert.up_proj",
                    mlp + "shared_expert.up_proj", sharedIntermediate, hidden);
            linear(result, mlp + "shared_expert.down_proj",
                    mlp + "shared_expert.down_proj", hidden, sharedIntermediate);
            linear(result, mlp + "shared_expert_gate",
                    mlp + "shared_expert_gate", 1, hidden);
        }

        vector(result, "model.norm.weight", "model.norm.weight", hidden);
        return Map.copyOf(result);
    }

    private static void embedding(Map<String, TensorSpec> result,
            String checkpoint, String parameter, int vocabulary, int dimension) {
        add(result, checkpoint, parameter, vocabulary, dimension);
    }

    private static void linear(Map<String, TensorSpec> result,
            String checkpoint, String parameter, int output, int input) {
        add(result, checkpoint + ".weight", parameter + ".weight", output, input);
    }

    private static void vector(Map<String, TensorSpec> result,
            String checkpoint, String parameter, int... shape) {
        add(result, checkpoint, parameter, shape);
    }

    private static void add(Map<String, TensorSpec> result,
            String suffix, String parameter, int... shape) {
        String name = CHECKPOINT_PREFIX + suffix;
        if (result.put(name, new TensorSpec(parameter, shape)) != null) {
            throw new IllegalStateException("duplicate Qwen3-Omni Talker tensor " + name);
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
            for (int axis = 0; axis < shape.length; axis++) {
                if (actual[axis] != shape[axis]) return false;
            }
            return true;
        }
        public String shapeDescription() { return java.util.Arrays.toString(shape); }
    }

    public record Mapping(Map<String, String> parameterBindings, int expectedTensorCount) {
        public Mapping {
            parameterBindings = Map.copyOf(Objects.requireNonNull(parameterBindings, "parameterBindings"));
            if (expectedTensorCount <= 0 || parameterBindings.size() != expectedTensorCount) {
                throw new IllegalArgumentException("Qwen3-Omni Talker checkpoint is incomplete");
            }
        }
    }
}
