package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Validates and maps the Hugging Face Qwen3-Omni code-predictor checkpoint
 * tensors to stable Aljabr parameter names.
 *
 * <p>This schema intentionally describes the small residual-codebook
 * transformer only. It does not map the main Talker language model or perform
 * tensor loading. Q/K/V and gate/up remain separate checkpoint tensors; a
 * later loader may pack them after validating the complete set.</p>
 */
public final class Qwen3OmniMoeCodePredictorCheckpointMapper {
    public static final String CHECKPOINT_PREFIX = "talker.code_predictor.";
    private static final Set<String> SUPPORTED_DTYPES = Set.of("F32", "F16", "BF16");

    public Mapping mapMetadata(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> metadata) {
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(metadata, "metadata");
        Map<String, TensorSpec> expected = expectedTensors(talker);
        Map<String, String> bindings = new LinkedHashMap<>();
        Set<String> missing = new TreeSet<>(expected.keySet());
        Set<String> unexpected = new TreeSet<>();

        for (Map.Entry<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> entry
                : metadata.entrySet()) {
            String checkpointName = Objects.requireNonNull(entry.getKey(), "checkpoint tensor name");
            if (!checkpointName.startsWith(CHECKPOINT_PREFIX)) continue;
            TensorSpec spec = expected.get(checkpointName);
            if (spec == null) {
                unexpected.add(checkpointName);
                continue;
            }
            var tensor = Objects.requireNonNull(entry.getValue(), "tensor metadata");
            if (!spec.matchesShape(tensor.shape())) {
                throw new IllegalArgumentException("Qwen3-Omni code-predictor tensor '" + checkpointName
                        + "' must have shape " + spec.shapeDescription()
                        + ", got " + tensor.shapeDescription());
            }
            if (!SUPPORTED_DTYPES.contains(tensor.dtype())) {
                throw new IllegalArgumentException("Qwen3-Omni code-predictor tensor '" + checkpointName
                        + "' uses unsupported dtype '" + tensor.dtype() + "'");
            }
            missing.remove(checkpointName);
            bindings.put(checkpointName, spec.parameterName());
        }
        if (!missing.isEmpty() || !unexpected.isEmpty()) {
            throw new IllegalArgumentException("Qwen3-Omni code-predictor checkpoint mismatch: missing="
                    + missing + ", unexpected=" + unexpected);
        }
        return new Mapping(bindings, expected.size());
    }

    /**
     * Binds already-decoded checkpoint tensors to the parameter names consumed
     * by {@link Qwen3OmniMoeCodePredictor}. The input map may contain tensors
     * from the rest of the Talker checkpoint; only this predictor's namespace
     * is considered. The returned map contains borrowed references and does not
     * change ownership.
     *
     * <p>When the returned parameters are passed to the predictor constructor,
     * ownership of the consumed tensors transfers to the predictor's modules.
     * Do not release those tensors separately after successful construction.
     * Tensors outside this predictor's namespace remain caller-owned.</p>
     *
     * <p>This method does not decode SafeTensors or allocate/copy tensor data.
     * It is the boundary between a storage-specific reader and the model.</p>
     */
    public Map<String, Tensor> mapParameters(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Tensor> checkpointTensors) {
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(checkpointTensors, "checkpointTensors");
        Map<String, TensorSpec> expected = expectedTensors(talker);
        Map<String, Tensor> parameters = new LinkedHashMap<>();
        Set<String> missing = new TreeSet<>(expected.keySet());
        Set<String> unexpected = new TreeSet<>();

        for (Map.Entry<String, Tensor> entry : checkpointTensors.entrySet()) {
            String checkpointName = Objects.requireNonNull(entry.getKey(), "checkpoint tensor name");
            if (!checkpointName.startsWith(CHECKPOINT_PREFIX)) continue;
            TensorSpec spec = expected.get(checkpointName);
            if (spec == null) {
                unexpected.add(checkpointName);
                continue;
            }
            Tensor tensor = Objects.requireNonNull(entry.getValue(),
                    "checkpoint tensor " + checkpointName);
            if (!spec.matchesShape(tensor.shape().dims())) {
                throw new IllegalArgumentException("Qwen3-Omni code-predictor tensor '"
                        + checkpointName + "' must have shape " + spec.shapeDescription()
                        + ", got " + tensor.shape());
            }
            missing.remove(checkpointName);
            parameters.put(spec.parameterName(), tensor);
        }
        if (!missing.isEmpty() || !unexpected.isEmpty()) {
            throw new IllegalArgumentException("Qwen3-Omni code-predictor tensor binding mismatch: missing="
                    + missing + ", unexpected=" + unexpected);
        }
        return Map.copyOf(parameters);
    }

    public Map<String, TensorSpec> expectedTensors(Qwen3OmniMoeConfig.TalkerConfig talker) {
        Objects.requireNonNull(talker, "talker");
        Qwen3OmniMoeConfig.CodePredictorConfig config = talker.codePredictor();
        int hidden = config.hiddenSize();
        int intermediate = config.intermediateSize();
        int head = config.headDimension();
        int vocabulary = config.vocabularySize();
        int groups = config.codeGroups();
        Map<String, TensorSpec> result = new LinkedHashMap<>();

        // The predictor consumes one already-generated codebook and predicts
        // the remaining codebooks; it therefore owns groups - 1 embeddings/heads.
        for (int group = 0; group < groups - 1; group++) {
            embedding(result, "model.codec_embedding." + group + ".weight",
                    "code_predictor.model.codec_embedding." + group + ".weight",
                    vocabulary, talker.text().hiddenSize());
            linear(result, "lm_head." + group,
                    "code_predictor.lm_head." + group, vocabulary, hidden, false);
        }

        for (int layer = 0; layer < config.layers(); layer++) {
            String checkpoint = "model.layers." + layer + ".";
            String parameter = "code_predictor.model.layers." + layer + ".";
            vector(result, checkpoint + "input_layernorm.weight", parameter + "input_layernorm.weight", hidden);
            vector(result, checkpoint + "post_attention_layernorm.weight", parameter + "post_attention_layernorm.weight", hidden);

            String attention = checkpoint + "self_attn.";
            String attentionParameter = parameter + "self_attn.";
            linear(result, attention + "q_proj", attentionParameter + "q_proj",
                    config.attentionHeads() * head, hidden, false);
            linear(result, attention + "k_proj", attentionParameter + "k_proj",
                    config.keyValueHeads() * head, hidden, false);
            linear(result, attention + "v_proj", attentionParameter + "v_proj",
                    config.keyValueHeads() * head, hidden, false);
            linear(result, attention + "o_proj", attentionParameter + "o_proj",
                    hidden, config.attentionHeads() * head, false);
            vector(result, attention + "q_norm.weight", attentionParameter + "q_norm.weight", head);
            vector(result, attention + "k_norm.weight", attentionParameter + "k_norm.weight", head);

            String mlp = checkpoint + "mlp.";
            String mlpParameter = parameter + "mlp.";
            linear(result, mlp + "gate_proj", mlpParameter + "gate_proj", intermediate, hidden, false);
            linear(result, mlp + "up_proj", mlpParameter + "up_proj", intermediate, hidden, false);
            linear(result, mlp + "down_proj", mlpParameter + "down_proj", hidden, intermediate, false);
        }

        vector(result, "model.norm.weight", "code_predictor.model.norm.weight", hidden);
        linear(result, "small_to_mtp_projection", "code_predictor.small_to_mtp_projection",
                config.hiddenSize(), talker.text().hiddenSize(), true);
        return Map.copyOf(result);
    }

    private static void embedding(Map<String, TensorSpec> result, String checkpoint,
            String parameter, int vocabulary, int dimension) {
        add(result, checkpoint, parameter, vocabulary, dimension);
    }

    private static void linear(Map<String, TensorSpec> result, String checkpoint,
            String parameter, int output, int input, boolean bias) {
        add(result, checkpoint + ".weight", parameter + ".weight", output, input);
        if (bias) vector(result, checkpoint + ".bias", parameter + ".bias", output);
    }

    private static void vector(Map<String, TensorSpec> result, String checkpoint,
            String parameter, int width) {
        add(result, checkpoint, parameter, width);
    }

    private static void add(Map<String, TensorSpec> result, String suffix,
            String parameter, int... shape) {
        String name = CHECKPOINT_PREFIX + suffix;
        if (result.put(name, new TensorSpec(parameter, shape)) != null) {
            throw new IllegalStateException("duplicate Qwen3-Omni code-predictor tensor " + name);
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
                throw new IllegalArgumentException("Qwen3-Omni code-predictor checkpoint is incomplete");
            }
        }
    }
}
