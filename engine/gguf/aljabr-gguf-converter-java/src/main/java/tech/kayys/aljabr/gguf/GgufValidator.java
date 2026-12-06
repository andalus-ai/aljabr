package tech.kayys.aljabr.converter.java.gguf;

<<<<<<< HEAD
import tech.kayys.aljabr.gguf.core.*;


import java.io.IOException;
import java.nio.file.Path;
import java.util.*;

/**
 * GGUF file validator - checks spec compliance.
 * @author bhangun
 */
public final class GgufValidator {

    public static record ValidationResult(boolean valid, List<String> errors, List<String> warnings) {
=======
import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.gguf.loader.GGUFModel;
import tech.kayys.aljabr.gguf.loader.GGUFParser;
import tech.kayys.aljabr.gguf.loader.GGUFReader;
import tech.kayys.aljabr.gguf.loader.GGUFTensorInfo;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

/**
 * Validates GGUF structure and selected model metadata invariants.
 *
 * <p>Uses the canonical structural parser. Validation does not materialize
 * the tensor-data section into a heap byte array.
 */
public final class GgufValidator {

    private GgufValidator() {
    }

    public record ValidationResult(boolean valid, List<String> errors, List<String> warnings) {
        public ValidationResult {
            errors = List.copyOf(errors);
            warnings = List.copyOf(warnings);
        }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    public static ValidationResult validate(Path path) throws IOException {
        return validate(path, GgufArchitectureSchemaRegistry.defaults());
    }

    /**
     * Validates a GGUF file using the supplied architecture metadata profiles.
     * The registry supplements the common dimension checks; it does not replace
     * structural or tokenizer validation.
     */
    public static ValidationResult validate(
            Path path,
            GgufArchitectureSchemaRegistry architectureSchemas) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(architectureSchemas, "architectureSchemas");
        List<String> errors = new ArrayList<>();
        List<String> warnings = new ArrayList<>();

<<<<<<< HEAD
        try (GgufReader reader = new GgufReader(path)) {
            GgufModel model = reader.read(); // Use in-memory for validation

            // Check magic
            // Already handled in reader

            // Check required metadata
            if (!model.getMeta("general.architecture").isPresent()) {
                errors.add("Missing required metadata: general.architecture");
            }

            String arch = model.architecture();

            // Check architecture-specific required keys
            if ("llama".equals(arch)) {
                checkRequiredKey(model, "llama.block_count", errors);
                checkRequiredKey(model, "llama.embedding_length", errors);
                checkRequiredKey(model, "llama.feed_forward_length", errors);
                checkRequiredKey(model, "llama.attention.head_count", errors);
                checkRequiredKey(model, "llama.context_length", errors);
            }

            // Check tensor offsets
            long dataStart = -1;
            Set<String> tensorNames = new HashSet<>();
            Map<Long, GGUFTensorInfo> offsetMap = new HashMap<>();

            for (GGUFTensorInfo ti : model.tensors()) {
                // Check duplicate names
                if (!tensorNames.add(ti.name())) {
                    errors.add("Duplicate tensor name: " + ti.name());
                }

                // Check offset alignment
                if (ti.dataOffset() % model.alignment() != 0) {
                    errors.add("Tensor " + ti.name() + " offset " + ti.dataOffset() +
                            " not aligned to " + model.alignment());
                }

                // Check overlapping tensors
                GGUFTensorInfo overlapping = offsetMap.get(ti.dataOffset());
                if (overlapping != null) {
                    errors.add("Tensor " + ti.name() + " overlaps with " +
                            overlapping.name() + " at offset " + ti.dataOffset());
                }
                offsetMap.put(ti.dataOffset(), ti);

                // Track data start
                if (dataStart < 0 || ti.dataOffset() < dataStart) {
                    dataStart = ti.dataOffset();
                }
            }

            // Check tokenizer presence
            if (!model.getMeta("tokenizer.ggml.model").isPresent()) {
                warnings.add("No tokenizer metadata found");
            } else {
                String tokenizerModel = model.getMeta("tokenizer.ggml.model")
                        .map(GgufMetaValue::asString)
                        .orElse("");
                if ("gpt2".equalsIgnoreCase(tokenizerModel)
                        && !model.getMeta("tokenizer.ggml.merges").isPresent()) {
                    errors.add("Missing required metadata for gpt2 tokenizer: tokenizer.ggml.merges");
                }
            }

            // Check shape consistency
            model.getMeta(arch + ".embedding_length").ifPresent(embLen -> {
                long expected = embLen.asUInt32();
                model.findTensor("token_embd.weight").ifPresent(tensor -> {
                    if (tensor.shape().length > 0 && tensor.shape()[0] != expected) {
                        warnings.add("token_embd.weight dim " + tensor.shape()[0] +
                                " doesn't match embedding_length " + expected);
                    }
                });
            });
=======
        try (GGUFReader reader = new GGUFReader(path)) {
            final GGUFModel model;
            try {
                model = new GGUFParser().parse(reader.segment(), reader.arena());
            } catch (IllegalArgumentException | UnsupportedOperationException exception) {
                errors.add("Invalid GGUF structure: " + exception.getMessage());
                return new ValidationResult(false, errors, warnings);
            }
            var metadata = model.metadata();

            Object architectureValue = metadata.get("general.architecture");
            String architecture = null;
            if (architectureValue instanceof String value && !value.isBlank()) {
                architecture = value;
            } else {
                errors.add("Required metadata general.architecture must be a non-empty string");
            }

            if (architecture != null) {
                validateArchitectureMetadata(
                        metadata, architecture, architectureSchemas.schemaFor(architecture).orElse(null), errors);
            }

            long alignment = metadata.get("general.alignment") instanceof Number number
                    ? number.longValue() : 32;
            long tensorDataBytes = reader.segment().byteSize() - model.dataStart();
            Set<String> tensorNames = new HashSet<>();
            List<GGUFTensorInfo> tensors = model.tensors();

            for (var tensor : tensors) {
                if (!tensorNames.add(tensor.name())) {
                    errors.add("Duplicate tensor name: " + tensor.name());
                }
                if (tensor.offset() % alignment != 0) {
                    errors.add("Tensor " + tensor.name() + " offset " + tensor.offset()
                            + " not aligned to " + alignment);
                }
                if (tensor.offset() > tensorDataBytes
                        || tensor.sizeInBytes() > tensorDataBytes - tensor.offset()) {
                    errors.add("Tensor " + tensor.name() + " payload range exceeds the GGUF tensor-data section");
                }
                try {
                    GgmlType.fromId(tensor.typeId());
                } catch (IllegalArgumentException exception) {
                    errors.add("Tensor " + tensor.name() + " has unknown GGML type id " + tensor.typeId());
                }
            }

            var orderedTensors = tensors.stream()
                    .sorted(Comparator.comparingLong(GGUFTensorInfo::offset))
                    .toList();
            long furthestEnd = -1;
            String furthestEndTensor = null;
            for (var tensor : orderedTensors) {
                if (furthestEnd > tensor.offset()) {
                    errors.add("Tensor " + tensor.name() + " overlaps with " + furthestEndTensor
                            + " at offset " + tensor.offset());
                }
                try {
                    long tensorEnd = Math.addExact(tensor.offset(), tensor.sizeInBytes());
                    if (tensorEnd > furthestEnd) {
                        furthestEnd = tensorEnd;
                        furthestEndTensor = tensor.name();
                    }
                } catch (ArithmeticException exception) {
                    errors.add("Tensor " + tensor.name() + " payload range overflows");
                    furthestEnd = Long.MAX_VALUE;
                    furthestEndTensor = tensor.name();
                }
            }

            validateTokenizerMetadata(metadata, warnings, errors);

            Object embeddingLength = metadata.get(architecture + ".embedding_length");
            if (embeddingLength instanceof Number expected) {
                model.tensors().stream()
                        .filter(tensor -> "token_embd.weight".equals(tensor.name()))
                        .findFirst()
                        .ifPresent(tensor -> {
                            if (tensor.shape().length > 0 && tensor.shape()[0] != expected.longValue()) {
                                warnings.add("token_embd.weight dim " + tensor.shape()[0]
                                        + " doesn't match embedding_length " + expected.longValue());
                            }
                        });
            }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        }

        return new ValidationResult(errors.isEmpty(), errors, warnings);
    }

<<<<<<< HEAD
<<<<<<< HEAD
    private static void checkRequiredKey(GgufModel model, String key, List<String> errors) {
        if (!model.getMeta(key).isPresent()) {
            errors.add("Missing required metadata: " + key);
        }
    }
=======
    private static void checkRequiredKey(
=======
    private static void validateTokenizerMetadata(
            java.util.Map<String, Object> metadata,
            List<String> warnings,
            List<String> errors) {
        String modelKey = "tokenizer.ggml.model";
        String tokensKey = "tokenizer.ggml.tokens";
        Object modelValue = metadata.get(modelKey);
        Object tokensValue = metadata.get(tokensKey);

        if (modelValue == null) {
            boolean hasTokenizerMetadata = metadata.keySet().stream()
                    .anyMatch(key -> key.startsWith("tokenizer.ggml."));
            if (hasTokenizerMetadata) {
                errors.add("Tokenizer metadata is present but tokenizer.ggml.model is missing");
            } else {
                warnings.add("No tokenizer metadata found");
            }
            validateTokenizerSpecialTokenIds(metadata, errors);
            return;
        }
        if (!(modelValue instanceof String tokenizerModel) || tokenizerModel.isBlank()) {
            errors.add("Metadata tokenizer.ggml.model must be a non-empty string");
            validateTokenizerSpecialTokenIds(metadata, errors);
            return;
        }
        if (!(tokensValue instanceof List<?> tokens) || tokens.isEmpty()
                || tokens.stream().anyMatch(token -> !(token instanceof String))) {
            errors.add("Metadata tokenizer.ggml.tokens must be a non-empty string array");
            validateTokenizerSpecialTokenIds(metadata, errors);
            return;
        }

        validateTokenizerNumericArray(metadata, "tokenizer.ggml.scores", tokens.size(), false, errors);
        validateTokenizerNumericArray(metadata, "tokenizer.ggml.token_type", tokens.size(), true, errors);
        validateOptionalStringArray(metadata, "tokenizer.ggml.added_tokens", errors);

        Object mergesValue = metadata.get("tokenizer.ggml.merges");
        if (requiresBpeMerges(tokenizerModel)) {
            if (!(mergesValue instanceof List<?> merges) || merges.isEmpty()
                    || merges.stream().anyMatch(merge -> !(merge instanceof String))) {
                errors.add("Metadata tokenizer.ggml.merges must be a non-empty string array for "
                        + tokenizerModel + " tokenizer");
            }
        } else if (metadata.containsKey("tokenizer.ggml.merges")
                && (!(mergesValue instanceof List<?> merges)
                || merges.stream().anyMatch(merge -> !(merge instanceof String)))) {
            errors.add("Metadata tokenizer.ggml.merges must be a string array");
        }

        validateTokenizerSpecialTokenIds(metadata, errors);
    }

    private static boolean requiresBpeMerges(String tokenizerModel) {
        return "gpt2".equalsIgnoreCase(tokenizerModel)
                || "llama-bpe".equalsIgnoreCase(tokenizerModel);
    }

    private static void validateTokenizerNumericArray(
            java.util.Map<String, Object> metadata,
            String key,
            int expectedLength,
            boolean requireIntegers,
            List<String> errors) {
        if (!metadata.containsKey(key)) {
            return;
        }
        Object value = metadata.get(key);
        if (!(value instanceof List<?> values) || values.size() != expectedLength
                || values.stream().anyMatch(element -> !isValidTokenizerNumber(element, requireIntegers))) {
            errors.add("Metadata " + key + " must be an array of "
                    + (requireIntegers ? "integers" : "finite numbers") + " with "
                    + expectedLength + " entries matching tokenizer.ggml.tokens");
        }
    }

    private static boolean isValidTokenizerNumber(Object value, boolean requireInteger) {
        if (!(value instanceof Number number) || !Double.isFinite(number.doubleValue())) {
            return false;
        }
        return !requireInteger || number.doubleValue() == (double) number.longValue();
    }

    private static void validateOptionalStringArray(
>>>>>>> 38d5e6f0c461a09acd2df1133ca9f91924be173b
            java.util.Map<String, Object> metadata,
            String key,
            List<String> errors) {
        if (!metadata.containsKey(key)) {
            return;
        }
        Object value = metadata.get(key);
        if (!(value instanceof List<?> values)
                || values.stream().anyMatch(element -> !(element instanceof String))) {
            errors.add("Metadata " + key + " must be a string array");
        }
    }

    private static void validateTokenizerSpecialTokenIds(
            java.util.Map<String, Object> metadata,
            List<String> errors) {
        Object tokensValue = metadata.get("tokenizer.ggml.tokens");
        int vocabularySize = tokensValue instanceof List<?> tokens ? tokens.size() : -1;
        List<String> specialTokenKeys = List.of(
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.unknown_token_id",
                "tokenizer.ggml.separator_token_id",
                "tokenizer.ggml.padding_token_id");

        for (String key : specialTokenKeys) {
            if (!metadata.containsKey(key)) {
                continue;
            }
            Object value = metadata.get(key);
            if (!(value instanceof Number number)) {
                errors.add("Metadata " + key + " must be an unsigned 32-bit integer");
                continue;
            }

            double numericValue = number.doubleValue();
            long tokenId = number.longValue();
            if (!Double.isFinite(numericValue) || numericValue != (double) tokenId
                    || tokenId < 0 || numericValue > 0xFFFF_FFFFL) {
                errors.add("Metadata " + key + " must be an unsigned 32-bit integer");
                continue;
            }
            if (vocabularySize >= 0 && tokenId >= vocabularySize) {
                errors.add("Metadata " + key + " value " + tokenId
                        + " is outside tokenizer.ggml.tokens vocabulary size " + vocabularySize);
            }
        }
    }

    private static final Set<String> POSITIVE_ARCHITECTURE_DIMENSIONS = Set.of(
            "block_count",
            "embedding_length",
            "feed_forward_length",
            "context_length",
            "vocab_size",
            "attention.head_count",
            "attention.head_count_kv",
            "attention.key_length",
            "attention.value_length",
            "rope.dimension_count",
            "expert_count",
            "expert_used_count");

    private static void validateArchitectureMetadata(
            java.util.Map<String, Object> metadata,
            String architecture,
            GgufArchitectureSchemaRegistry.ArchitectureSchema schema,
            List<String> errors) {
        Set<String> dimensions = new TreeSet<>(POSITIVE_ARCHITECTURE_DIMENSIONS);
        Set<String> requiredFields = schema == null
                ? Set.of()
                : new TreeSet<>(schema.requiredPositiveIntegerFields());
        dimensions.addAll(requiredFields);

        for (String dimension : dimensions) {
            String key = architecture + "." + dimension;
            if (metadata.containsKey(key)) {
                checkPositiveIntegerMetadata(metadata, key, errors);
            } else if (requiredFields.contains(dimension)) {
                errors.add("Missing required metadata: " + key);
            }
        }
    }

    private static void checkPositiveIntegerMetadata(
            java.util.Map<String, Object> metadata,
            String key,
            List<String> errors) {
        Object value = metadata.get(key);
        if (!(value instanceof Number number)) {
            errors.add("Metadata " + key + " must be a positive integer");
            return;
        }
        long integerValue = number.longValue();
        if (integerValue <= 0 || !Double.isFinite(number.doubleValue())
                || number.doubleValue() != (double) integerValue) {
            errors.add("Metadata " + key + " must be a positive integer");
        }
    }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
}
