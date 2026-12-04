package tech.kayys.aljabr.models.qwen3asr;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

/** Storage-neutral parameter schema for the shared Qwen3 text backbone. */
public final class Qwen3AsrTextCheckpointMapper {
    public static final String PREFIX = "thinker.model.";
    private static final Set<String> DTYPES = Set.of("F32", "F16", "BF16");

    public Map<String, TensorSpec> expectedTensors(
            Qwen3AsrConfig.TextDecoderConfig config, boolean tiedEmbeddings) {
        Objects.requireNonNull(config, "config");
        Map<String, TensorSpec> result = new LinkedHashMap<>();
        int h = config.hiddenSize(), f = config.intermediateSize(), d = config.headDimension();
        int kv = Math.multiplyExact(config.keyValueHeads(), d);
        add(result, "embed_tokens.weight", "text.embedding.weight", config.vocabularySize(), h);
        for (int i = 0; i < config.layers(); i++) {
            String hf = "layers." + i + ".", p = "text.layers." + i + ".";
            add(result, hf + "input_layernorm.weight", p + "attention_norm.scale", h);
            add(result, hf + "self_attn.q_proj.weight", p + "attention.query.weight", h, h);
            add(result, hf + "self_attn.k_proj.weight", p + "attention.key.weight", kv, h);
            add(result, hf + "self_attn.v_proj.weight", p + "attention.value.weight", kv, h);
            add(result, hf + "self_attn.o_proj.weight", p + "attention.output.weight", h, h);
            add(result, hf + "self_attn.q_norm.weight", p + "attention.query_norm.scale", d);
            add(result, hf + "self_attn.k_norm.weight", p + "attention.key_norm.scale", d);
            add(result, hf + "post_attention_layernorm.weight", p + "feed_forward_norm.scale", h);
            add(result, hf + "mlp.gate_proj.weight", p + "feed_forward.gate.weight", f, h);
            add(result, hf + "mlp.up_proj.weight", p + "feed_forward.up.weight", f, h);
            add(result, hf + "mlp.down_proj.weight", p + "feed_forward.down.weight", h, f);
        }
        add(result, "norm.weight", "text.final_norm.scale", h);
        if (!tiedEmbeddings) add(result, "lm_head.weight", "text.lm_head.weight", config.vocabularySize(), h);
        return Map.copyOf(result);
    }

    public Mapping mapMetadata(Qwen3AsrConfig.TextDecoderConfig config, boolean tiedEmbeddings,
            Map<String, TensorMetadata> metadata) {
        Objects.requireNonNull(metadata, "metadata");
        Map<String, TensorSpec> expected = expectedTensors(config, tiedEmbeddings);
        Set<String> missing = new TreeSet<>(expected.keySet()), unexpected = new TreeSet<>();
        Map<String, String> bindings = new LinkedHashMap<>();
        int count = 0;
        for (Map.Entry<String, TensorMetadata> entry : metadata.entrySet()) {
            String name = Objects.requireNonNull(entry.getKey(), "tensor name");
            if (!name.startsWith(PREFIX)) continue;
            count++;
            TensorSpec spec = expected.get(name);
            if (spec == null) { unexpected.add(name); continue; }
            TensorMetadata actual = Objects.requireNonNull(entry.getValue(), "tensor metadata");
            if (!DTYPES.contains(actual.dtype())) throw new IllegalArgumentException(
                    "unsupported dtype for " + name + ": " + actual.dtype());
            if (!spec.matches(actual.shape())) throw new IllegalArgumentException(
                    "shape mismatch for " + name + ": expected " + spec.shapeDescription()
                            + ", got " + actual.shapeDescription());
            missing.remove(name);
            bindings.put(name, spec.parameterName());
        }
        if (!missing.isEmpty() || !unexpected.isEmpty()) throw new IllegalArgumentException(
                "Qwen3-ASR text checkpoint mismatch: missing=" + missing + ", unexpected=" + unexpected);
        if (bindings.size() != expected.size()) throw new IllegalArgumentException("incomplete text checkpoint");
        return new Mapping(bindings, count, tiedEmbeddings);
    }

    private static void add(Map<String, TensorSpec> target, String suffix, String parameter, int... shape) {
        String name = PREFIX + suffix;
        if (target.put(name, new TensorSpec(parameter, shape)) != null)
            throw new IllegalStateException("duplicate text checkpoint tensor " + name);
    }

    public record TensorSpec(String parameterName, int[] shape) {
        public TensorSpec {
            if (parameterName == null || parameterName.isBlank()) throw new IllegalArgumentException("blank parameterName");
            shape = Objects.requireNonNull(shape, "shape").clone();
            for (int n : shape) if (n <= 0) throw new IllegalArgumentException("dimensions must be positive");
        }
        @Override public int[] shape() { return shape.clone(); }
        public boolean matches(long[] actual) {
            if (actual == null || actual.length != shape.length) return false;
            for (int i = 0; i < shape.length; i++) if (actual[i] != shape[i]) return false;
            return true;
        }
        public String shapeDescription() { return java.util.Arrays.toString(shape); }
    }

    public record TensorMetadata(String dtype, long[] shape) {
        public TensorMetadata {
            if (dtype == null || dtype.isBlank()) throw new IllegalArgumentException("blank dtype");
            dtype = dtype.toUpperCase(java.util.Locale.ROOT);
            shape = Objects.requireNonNull(shape, "shape").clone();
        }
        @Override public long[] shape() { return shape.clone(); }
        public String shapeDescription() { return java.util.Arrays.toString(shape); }
    }

    public record Mapping(Map<String, String> parameterBindings, int checkpointTensorCount,
            boolean tiedEmbeddings) {
        public Mapping {
            parameterBindings = Map.copyOf(Objects.requireNonNull(parameterBindings, "parameterBindings"));
            if (parameterBindings.isEmpty() || checkpointTensorCount < parameterBindings.size())
                throw new IllegalArgumentException("invalid text checkpoint mapping counts");
        }
    }
}
