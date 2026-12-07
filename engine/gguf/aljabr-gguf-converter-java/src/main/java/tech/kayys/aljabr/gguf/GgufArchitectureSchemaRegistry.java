package tech.kayys.aljabr.converter.java.gguf;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Immutable registry of architecture-specific GGUF metadata requirements.
 *
 * <p>Field names are architecture-relative metadata suffixes. Every required
 * field is validated as a positive integer when the corresponding architecture
 * is checked by {@link GgufValidator}.
 */
public final class GgufArchitectureSchemaRegistry {

    private static final GgufArchitectureSchemaRegistry DEFAULTS = builder()
            .register("llama", List.of(
                    "block_count",
                    "embedding_length",
                    "feed_forward_length",
                    "attention.head_count",
                    "context_length"))
            // Gemma 4 emits feed_forward_length and attention.head_count_kv
            // as per-layer arrays for heterogeneous layer configurations.
            // Keep the required profile to scalar dimensions emitted by the mapper.
            .register("gemma4", List.of(
                    "block_count",
                    "embedding_length",
                    "attention.head_count",
                    "context_length",
                    "vocab_size"))
            // Qwen2 and its supported config variants use the shared scalar
            // transformer dimensions emitted by LlamaArchMapper.
            .register("qwen2", List.of(
                    "block_count",
                    "embedding_length",
                    "feed_forward_length",
                    "attention.head_count",
                    "context_length"))
            .build();

    private final Map<String, ArchitectureSchema> schemas;

    private GgufArchitectureSchemaRegistry(Map<String, ArchitectureSchema> schemas) {
        this.schemas = Map.copyOf(schemas);
    }

    /**
     * Returns the built-in schemas for Llama-compatible, Gemma 4, and Qwen2
     * metadata profiles. Other architectures remain permissive until their
     * required fields are established by converter or fixture evidence.
     */
    public static GgufArchitectureSchemaRegistry defaults() {
        return DEFAULTS;
    }

    public static Builder builder() {
        return new Builder();
    }

    /**
     * Creates a builder pre-populated with this registry's schemas.
     * Use this to extend the defaults without replacing existing profiles.
     */
    public Builder toBuilder() {
        return new Builder(schemas);
    }

    public Optional<ArchitectureSchema> schemaFor(String architecture) {
        if (architecture == null || architecture.isBlank()) {
            return Optional.empty();
        }
        return Optional.ofNullable(schemas.get(architecture));
    }

    public record ArchitectureSchema(List<String> requiredPositiveIntegerFields) {
        public ArchitectureSchema {
            Objects.requireNonNull(requiredPositiveIntegerFields, "requiredPositiveIntegerFields");
            if (requiredPositiveIntegerFields.stream().anyMatch(
                    field -> field == null || field.isBlank())) {
                throw new IllegalArgumentException("Required metadata field names must be non-blank");
            }
            requiredPositiveIntegerFields = List.copyOf(requiredPositiveIntegerFields);
        }
    }

    public static final class Builder {
        private final Map<String, ArchitectureSchema> schemas = new LinkedHashMap<>();

        private Builder() {
        }

        private Builder(Map<String, ArchitectureSchema> initialSchemas) {
            schemas.putAll(initialSchemas);
        }

        public Builder register(String architecture, List<String> requiredPositiveIntegerFields) {
            if (architecture == null || architecture.isBlank()) {
                throw new IllegalArgumentException("Architecture name must be non-blank");
            }
            ArchitectureSchema schema = new ArchitectureSchema(requiredPositiveIntegerFields);
            if (schemas.putIfAbsent(architecture, schema) != null) {
                throw new IllegalArgumentException("Architecture schema already registered: " + architecture);
            }
            return this;
        }

        public GgufArchitectureSchemaRegistry build() {
            return new GgufArchitectureSchemaRegistry(schemas);
        }
    }
}
