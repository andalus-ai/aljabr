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
        GGUFTensorInfo tensor = tensor("truncated.weight", 0);
        GgufModel model = modelWithTensors(List.of(tensor));
        Path file = write(model, "truncated.gguf");
        byte[] serialized = Files.readAllBytes(file);

        // GgufWriter pads each tensor payload to the model alignment. Remove
        // that trailing padding plus one payload byte so the tensor itself,
        // rather than only its padding, is truncated.
        long payloadPadding = (model.alignment() - tensor.dataSize() % model.alignment())
                % model.alignment();
        int bytesToRemove = Math.toIntExact(payloadPadding + 1);
        Files.write(file, java.util.Arrays.copyOf(serialized, serialized.length - bytesToRemove));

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
    void acceptsNonLlamaArchitectureWithItsOwnDimensionMetadata() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("falcon"));
        model.addMeta("falcon.block_count", GgufMetaValue.ofUInt32(32));
        model.addMeta("falcon.embedding_length", GgufMetaValue.ofUInt32(4096));
        model.addMeta("falcon.attention.head_count", GgufMetaValue.ofUInt32(32));
        model.addMeta("falcon.attention.head_count_kv", GgufMetaValue.ofUInt32(8));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "valid-falcon-dimensions.gguf"));

        assertTrue(result.valid(), result.errors().toString());
    }

    @Test
    void rejectsInvalidPresentDimensionForNonLlamaArchitecture() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("gemma"));
        model.addMeta("gemma.block_count", GgufMetaValue.ofUInt32(28));
        model.addMeta("gemma.embedding_length", GgufMetaValue.ofFloat32(2048.5f));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "invalid-gemma-dimensions.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("gemma.embedding_length")
                        && error.contains("positive integer")));
    }

    @Test
    void doesNotRequireLlamaDimensionsForOtherArchitectures() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("mistral"));
        model.addMeta("mistral.embedding_length", GgufMetaValue.ofUInt32(4096));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "minimal-mistral-metadata.gguf"));

        assertTrue(result.valid(), result.errors().toString());
    }

    @Test
    void acceptsQwen2MetadataProducedBySharedArchitectureMapper() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("qwen2"));
        model.addMeta("qwen2.block_count", GgufMetaValue.ofUInt32(32));
        model.addMeta("qwen2.embedding_length", GgufMetaValue.ofUInt32(4096));
        model.addMeta("qwen2.feed_forward_length", GgufMetaValue.ofUInt32(11008));
        model.addMeta("qwen2.attention.head_count", GgufMetaValue.ofUInt32(32));
        model.addMeta("qwen2.context_length", GgufMetaValue.ofUInt32(32768));
        model.addMeta("qwen2.attention.head_count_kv", GgufMetaValue.ofUInt32(8));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "valid-qwen2-profile.gguf"));

        assertTrue(result.valid(), result.errors().toString());
    }

    @Test
    void rejectsQwen2MissingRequiredScalarDimension() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("qwen2"));
        model.addMeta("qwen2.block_count", GgufMetaValue.ofUInt32(32));
        model.addMeta("qwen2.embedding_length", GgufMetaValue.ofUInt32(4096));
        model.addMeta("qwen2.feed_forward_length", GgufMetaValue.ofUInt32(11008));
        model.addMeta("qwen2.attention.head_count", GgufMetaValue.ofUInt32(32));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "incomplete-qwen2-profile.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("Missing required metadata: qwen2.context_length")));
    }

    @Test
    void extendsDefaultArchitectureSchemasWithoutReplacingExistingProfiles() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("qwen2"));
        model.addMeta("qwen2.embedding_length", GgufMetaValue.ofUInt32(4096));
        model.setTensorData(new byte[0]);
        GgufArchitectureSchemaRegistry schemas = GgufArchitectureSchemaRegistry.builder()
                .register("qwen2", List.of("block_count", "embedding_length"))
                .build();

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "missing-qwen2-required-dimension.gguf"), schemas);

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("Missing required metadata: qwen2.block_count")));
    }

    @Test
    void extendsDefaultArchitectureSchemasWithoutReplacingLlamaProfile() throws Exception {
        GgufArchitectureSchemaRegistry schemas = GgufArchitectureSchemaRegistry.defaults()
                .toBuilder()
                .register("custom_arch", List.of("block_count", "embedding_length"))
                .build();

        assertTrue(schemas.schemaFor("llama").isPresent());
        assertTrue(schemas.schemaFor("custom_arch").isPresent());
    }

    @Test
    void validatesCustomArchitectureSchemaPositiveIntegerFields() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("custom"));
        model.addMeta("custom.hidden_size", GgufMetaValue.ofFloat32(1024.5f));
        model.setTensorData(new byte[0]);
        GgufArchitectureSchemaRegistry schemas = GgufArchitectureSchemaRegistry.builder()
                .register("custom", List.of("hidden_size"))
                .build();

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "invalid-custom-dimension.gguf"), schemas);

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("custom.hidden_size")
                        && error.contains("positive integer")));
    }

    @Test
    void defaultArchitectureSchemaPreservesLlamaRequirements() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("llama"));
        model.addMeta("llama.block_count", GgufMetaValue.ofUInt32(32));
        model.addMeta("llama.embedding_length", GgufMetaValue.ofUInt32(4096));
        model.addMeta("llama.feed_forward_length", GgufMetaValue.ofUInt32(11008));
        model.addMeta("llama.attention.head_count", GgufMetaValue.ofUInt32(32));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "missing-llama-context-length.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("Missing required metadata: llama.context_length")));
    }

    @Test
    void acceptsGemma4PerLayerDimensionArraysAndRequiredScalarMetadata() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("gemma4"));
        model.addMeta("gemma4.block_count", GgufMetaValue.ofUInt32(5));
        model.addMeta("gemma4.embedding_length", GgufMetaValue.ofUInt32(1536));
        model.addMeta("gemma4.attention.head_count", GgufMetaValue.ofUInt32(8));
        model.addMeta("gemma4.context_length", GgufMetaValue.ofUInt32(131072));
        model.addMeta("gemma4.vocab_size", GgufMetaValue.ofUInt32(262144));
        model.addMeta("gemma4.feed_forward_length", GgufMetaValue.ofUInt32Array(
                List.of(6144, 6144, 6144, 12288, 12288)));
        model.addMeta("gemma4.attention.head_count_kv", GgufMetaValue.ofUInt32Array(
                List.of(1, 1, 4, 1, 4)));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "valid-gemma4-per-layer-dimensions.gguf"));

        assertTrue(result.valid(), result.errors().toString());
    }

    @Test
    void requiresGemma4ScalarArchitectureDimensions() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("gemma4"));
        model.addMeta("gemma4.block_count", GgufMetaValue.ofUInt32(5));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "incomplete-gemma4-metadata.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("Missing required metadata: gemma4.embedding_length")));
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("Missing required metadata: gemma4.vocab_size")));
    }

    @Test
    void rejectsGemma4PerLayerArraysWithWrongLayerCount() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("gemma4"));
        model.addMeta("gemma4.block_count", GgufMetaValue.ofUInt32(3));
        model.addMeta("gemma4.embedding_length", GgufMetaValue.ofUInt32(512));
        model.addMeta("gemma4.attention.head_count", GgufMetaValue.ofUInt32(8));
        model.addMeta("gemma4.context_length", GgufMetaValue.ofUInt32(4096));
        model.addMeta("gemma4.vocab_size", GgufMetaValue.ofUInt32(32000));
        model.addMeta("gemma4.feed_forward_length", GgufMetaValue.ofUInt32Array(List.of(1024, 2048)));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "wrong-gemma4-layer-array-length.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("gemma4.feed_forward_length")
                        && error.contains("one value per gemma4.block_count layer")));
    }

    @Test
    void rejectsInvalidGemma4PerLayerDimensionArrayValues() throws Exception {
        GgufModel model = new GgufModel();
        model.addMeta("general.architecture", GgufMetaValue.ofString("gemma4"));
        model.addMeta("gemma4.block_count", GgufMetaValue.ofUInt32(2));
        model.addMeta("gemma4.embedding_length", GgufMetaValue.ofUInt32(512));
        model.addMeta("gemma4.attention.head_count", GgufMetaValue.ofUInt32(8));
        model.addMeta("gemma4.context_length", GgufMetaValue.ofUInt32(4096));
        model.addMeta("gemma4.vocab_size", GgufMetaValue.ofUInt32(32000));
        model.addMeta("gemma4.feed_forward_length", GgufMetaValue.ofInt32Array(List.of(1024, 0)));
        model.setTensorData(new byte[0]);

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "invalid-gemma4-per-layer-dimensions.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("gemma4.feed_forward_length")
                        && error.contains("array of positive integers")));
    }

    @Test
    void rejectsSpecialTokenIdOutsideVocabulary() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.bos_token_id", GgufMetaValue.ofUInt32(2));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "out-of-range-special-token.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("bos_token_id")
                        && error.contains("outside tokenizer.ggml.tokens")));
    }

    @Test
    void rejectsNegativeSpecialTokenId() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.eos_token_id", GgufMetaValue.ofInt32(-1));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "negative-special-token.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("eos_token_id")
                        && error.contains("unsigned 32-bit integer")));
    }

    @Test
    void rejectsFractionalSpecialTokenId() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.unknown_token_id", GgufMetaValue.ofFloat32(1.5f));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "fractional-special-token.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("unknown_token_id")
                        && error.contains("unsigned 32-bit integer")));
    }

    @Test
    void acceptsOptionalSpecialTokenIdsWithinVocabulary() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("llama"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b", "c")));
        model.addMeta("tokenizer.ggml.bos_token_id", GgufMetaValue.ofUInt32(0));
        model.addMeta("tokenizer.ggml.eos_token_id", GgufMetaValue.ofUInt32(2));
        model.addMeta("tokenizer.ggml.padding_token_id", GgufMetaValue.ofUInt32(1));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "valid-special-token-ids.gguf"));

        assertTrue(result.valid(), result.errors().toString());
    }

    @Test
    void rejectsAddedTokenizerTokensWithWrongElementType() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("llama"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.added_tokens", GgufMetaValue.ofInt32Array(List.of(1)));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "invalid-added-tokenizer-tokens.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.added_tokens must be a string array")));
    }

    @Test
    void acceptsOptionalAddedTokenizerTokens() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("llama"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.added_tokens", GgufMetaValue.ofStringArray(List.of("<extra>")));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "valid-added-tokenizer-tokens.gguf"));

        assertTrue(result.valid(), result.errors().toString());
    }

    @Test
    void rejectsTokenizerMetadataWithoutModel() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.added_tokens", GgufMetaValue.ofStringArray(List.of("<extra>")));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "tokenizer-metadata-without-model.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.model is missing")));
    }

    @Test
    void rejectsTokenizerScoreArrayWithNonFiniteValue() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("llama"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.scores", GgufMetaValue.ofFloat32Array(List.of(0.1f, Float.NaN)));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "non-finite-tokenizer-score.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.scores")));
    }

    @Test
    void rejectsTokenizerScoreArrayLengthMismatch() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("llama"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.scores", GgufMetaValue.ofFloat32Array(List.of(0.1f)));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "tokenizer-score-length-mismatch.gguf"));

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

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "fractional-tokenizer-types.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.token_type")
                        && error.contains("integers")));
    }

    @Test
    void requiresStringMergesForGpt2Tokenizer() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("gpt2"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.merges", GgufMetaValue.ofInt32Array(List.of(1, 2)));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "invalid-gpt2-merges.gguf"));

        assertFalse(result.valid());
        assertTrue(result.errors().stream()
                .anyMatch(error -> error.contains("tokenizer.ggml.merges")
                        && error.contains("non-empty string array")));
    }

    @Test
    void acceptsConsistentGpt2TokenizerMetadata() throws Exception {
        GgufModel model = modelWithTensors(List.of());
        model.addMeta("tokenizer.ggml.model", GgufMetaValue.ofString("gpt2"));
        model.addMeta("tokenizer.ggml.tokens", GgufMetaValue.ofStringArray(List.of("a", "b")));
        model.addMeta("tokenizer.ggml.scores", GgufMetaValue.ofFloat32Array(List.of(0.1f, 0.2f)));
        model.addMeta("tokenizer.ggml.token_type", GgufMetaValue.ofInt32Array(List.of(1, 1)));
        model.addMeta("tokenizer.ggml.merges", GgufMetaValue.ofStringArray(List.of("a b")));

        GgufValidator.ValidationResult result = GgufValidator.validate(
                write(model, "valid-gpt2-tokenizer.gguf"));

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
        // GgufWriter serializes each tensor followed by alignment padding,
        // including the final tensor. The backing blob must include that
        // padding because the writer advances by aligned payload lengths.
        long payloadSize = tensors.stream()
                .mapToLong(tensor -> alignUp(tensor.dataSize(), model.alignment()))
                .sum();
        model.setTensorData(new byte[Math.toIntExact(payloadSize)]);
        return model;
    }

    private static long alignUp(long size, long alignment) {
        return Math.addExact(size, alignment - 1) / alignment * alignment;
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
