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
