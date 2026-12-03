package tech.kayys.aljabr.converter.java.gguf;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.gguf.core.GGUFTensorInfo;
import tech.kayys.aljabr.gguf.core.GgufMetaValue;
import tech.kayys.aljabr.gguf.core.GgufModel;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GgufValidatorTest {

    @TempDir
    Path temporaryDirectory;

    @Test
    void reportsOverlappingTensorPayloadRanges() throws Exception {
        GgufModel model = modelWithTensors(List.of(
                tensor("first.weight", 0),
                tensor("second.weight", 0)));

        Path file = write(model, "overlapping.gguf");

        GgufValidator.ValidationResult result = GgufValidator.validate(file);

        assertFalse(result.valid());
        assertTrue(result.errors().stream().anyMatch(error -> error.contains("overlaps")));
    }

    @Test
    void reportsDuplicateTensorNames() throws Exception {
        GgufModel model = modelWithTensors(List.of(
                tensor("duplicate.weight", 0),
                tensor("duplicate.weight", 32)));

        Path file = write(model, "duplicate.gguf");

        GgufValidator.ValidationResult result = GgufValidator.validate(file);

        assertFalse(result.valid());
        assertTrue(result.errors().stream().anyMatch(error -> error.contains("Duplicate tensor name")));
    }

    @Test
    void reportsTensorPayloadTruncatedAfterSerialization() throws Exception {
        GgufModel model = modelWithTensors(List.of(tensor("truncated.weight", 0)));
        Path file = write(model, "truncated.gguf");
        byte[] serialized = Files.readAllBytes(file);
        Files.write(file, java.util.Arrays.copyOf(serialized, serialized.length - 1));

        GgufValidator.ValidationResult result = GgufValidator.validate(file);

        assertFalse(result.valid());
        assertTrue(result.errors().stream().anyMatch(error -> error.contains("payload range exceeds")));
    }

    @Test
    void reportsParserRejectedMetadataAsValidationError() throws Exception {
        java.nio.ByteBuffer buffer = java.nio.ByteBuffer.allocate(128)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        buffer.put("GGUF".getBytes(java.nio.charset.StandardCharsets.US_ASCII));
        buffer.putInt(3);
        buffer.putLong(0);
        buffer.putLong(1);
        putString(buffer, "general.alignment");
        buffer.putInt(6); // FLOAT32
        buffer.putFloat(32.5f);
        buffer.flip();
        Path malformed = temporaryDirectory.resolve("fractional-alignment.gguf");
        Files.write(malformed, buffer.array());

        GgufValidator.ValidationResult result = GgufValidator.validate(malformed);

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("Invalid GGUF structure")
                        && error.contains("general.alignment")));
    }

    @Test
    void rejectsNonStringArchitectureMetadata() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofUInt32(7));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(write(model, "invalid-architecture.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("general.architecture must be a non-empty string")));
    }

    @Test
    void rejectsNonPositiveLlamaDimensionMetadata() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("llama"));
        model.addMeta("llama.block_count", GgufMetaValue.ofUInt32(0));
        model.addMeta("llama.embedding_length", GgufMetaValue.ofUInt32(4096));
        model.addMeta("llama.feed_forward_length", GgufMetaValue.ofUInt32(11008));
        model.addMeta("llama.attention.head_count", GgufMetaValue.ofUInt32(32));
        model.addMeta("llama.context_length", GgufMetaValue.ofUInt32(4096));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(write(model, "invalid-llama-metadata.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("llama.block_count must be a positive integer")));
    }

    @Test
    void rejectsNonStringTokenizerModel() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofUInt32(1));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));

        GgufValidator.ValidationResult result = GgufValidator.validate(write(model, "invalid-tokenizer-model.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.model must be a non-empty string")));
    }

    @Test
    void rejectsTokenizerVocabularyWithWrongElementType() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("llama"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofInt32Array(List.of(1, 2)));

        GgufValidator.ValidationResult result = GgufValidator.validate(write(model, "invalid-tokenizer-tokens.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.tokens must be a non-empty string array")));
    }

    @Test
    void rejectsTokenizerScoreArrayLengthMismatch() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("llama"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.scores", GgufMetaValue.ofFloat32Array(List.of(0.1f)));

        GgufValidator.ValidationResult result = GgufValidator.validate(write(model, "invalid-tokenizer-scores.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.scores")
                        && error.contains("matching tokenizer.ggml.tokens")));
    }

    @Test
    void rejectsFractionalTokenizerTokenTypes() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("llama"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.token_type", GgufMetaValue.ofFloat32Array(List.of(1.0f, 1.5f)));

        GgufValidator.ValidationResult result = GgufValidator.validate(write(model, "invalid-tokenizer-types.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.token_type must be an array of integers")));
    }

    @Test
    void requiresStringMergesForGpt2Tokenizer() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("gpt2"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.merges", GgufMetaValue.ofInt32Array(List.of(1, 2)));

        GgufValidator.ValidationResult result = GgufValidator.validate(write(model, "invalid-tokenizer-merges.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.merges must be a non-empty string array")));
    }

    @Test
    void acceptsConsistentGpt2TokenizerMetadata() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("gpt2"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.scores", GgufMetaValue.ofFloat32Array(List.of(0.1f, 0.2f)));
        model.addMeta("tokenizer.ggml.token_type", GgufMetaValue.ofInt32Array(List.of(1, 1)));
        model.addMeta("tokenizer.ggml.merges", GgufMetaValue.ofStringArray(List.of("a b")));

        GgufValidator.ValidationResult result = GgufValidator.validate(write(model, "valid-gpt2-tokenizer.gguf"));

        assertTrue(result.valid(), result.errors().toString());
    }

    private static void putString(java.nio.ByteBuffer buffer, String value) {
        byte[] bytes = value.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        buffer.putLong(bytes.length);
        buffer.put(bytes);
    }

    private GgufModel modelWithTensors(List<GGUFTensorInfo> tensors) {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("test"));
        tensors.forEach(model::addTensor);
        int payloadSize = tensors.stream().mapToInt(tensor -> (int) tensor.dataSize()).sum();
        model.setTensorData(new byte[payloadSize]);
        return model;
    }

    private GGUFTensorInfo tensor(String name, long offset) {
        return new GGUFTensorInfo(name, new long[]{4}, GgmlType.F32, offset);
    }

    private Path write(GgufModel model, String fileName) throws Exception {
        Path path = temporaryDirectory.resolve(fileName);
        GgufWriter.write(model, path);
        return path;
    }
}
