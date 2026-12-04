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
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    public static ValidationResult validate(Path path) throws IOException {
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
            GGUFModel model = new GGUFParser()
                    .parse(reader.segment(), reader.arena());
            var metadata = model.metadata();

            if (!metadata.containsKey("general.architecture")) {
                errors.add("Missing required metadata: general.architecture");
            }
            String architecture = String.valueOf(metadata.getOrDefault("general.architecture", "unknown"));

            if ("llama".equals(architecture)) {
                checkRequiredKey(metadata, "llama.block_count", errors);
                checkRequiredKey(metadata, "llama.embedding_length", errors);
                checkRequiredKey(metadata, "llama.feed_forward_length", errors);
                checkRequiredKey(metadata, "llama.attention.head_count", errors);
                checkRequiredKey(metadata, "llama.context_length", errors);
            }

            long alignment = numberValue(metadata.get("general.alignment"), 32);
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
    private static void checkRequiredKey(GgufModel model, String key, List<String> errors) {
        if (!model.getMeta(key).isPresent()) {
            errors.add("Missing required metadata: " + key);
        }
    }
=======
    private static void checkRequiredKey(
            java.util.Map<String, Object> metadata,
            String key,
            List<String> errors) {
        if (!metadata.containsKey(key)) {
            errors.add("Missing required metadata: " + key);
        }
    }

    private static long numberValue(Object value, long fallback) {
        return value instanceof Number number ? number.longValue() : fallback;
    }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
}
