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
