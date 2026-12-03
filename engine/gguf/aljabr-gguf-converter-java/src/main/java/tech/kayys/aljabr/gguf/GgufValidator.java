package tech.kayys.aljabr.converter.java.gguf;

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
import java.util.Set;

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
    }

    public static ValidationResult validate(Path path) throws IOException {
        List<String> errors = new ArrayList<>();
        List<String> warnings = new ArrayList<>();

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

            if ("llama".equals(architecture)) {
                checkPositiveIntegerMetadata(metadata, "llama.block_count", errors);
                checkPositiveIntegerMetadata(metadata, "llama.embedding_length", errors);
                checkPositiveIntegerMetadata(metadata, "llama.feed_forward_length", errors);
                checkPositiveIntegerMetadata(metadata, "llama.attention.head_count", errors);
                checkPositiveIntegerMetadata(metadata, "llama.context_length", errors);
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

            Object tokenizerModel = metadata.get("tokenizer.ggml.model");
            if (tokenizerModel == null) {
                warnings.add("No tokenizer metadata found");
            } else if ("gpt2".equalsIgnoreCase(String.valueOf(tokenizerModel))
                    && !metadata.containsKey("tokenizer.ggml.merges")) {
                errors.add("Missing required metadata for gpt2 tokenizer: tokenizer.ggml.merges");
            }

            validateTokenizerSpecialTokenIds(metadata, errors);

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
        }

        return new ValidationResult(errors.isEmpty(), errors, warnings);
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

    private static void checkPositiveIntegerMetadata(
            java.util.Map<String, Object> metadata,
            String key,
            List<String> errors) {
        Object value = metadata.get(key);
        if (!(value instanceof Number number)) {
            errors.add(metadata.containsKey(key)
                    ? "Metadata " + key + " must be a positive integer"
                    : "Missing required metadata: " + key);
            return;
        }
        long integerValue = number.longValue();
        if (integerValue <= 0 || !Double.isFinite(number.doubleValue())
                || number.doubleValue() != (double) integerValue) {
            errors.add("Metadata " + key + " must be a positive integer");
        }
    }
}
