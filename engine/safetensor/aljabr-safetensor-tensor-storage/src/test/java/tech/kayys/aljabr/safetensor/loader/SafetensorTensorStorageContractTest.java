package tech.kayys.aljabr.safetensor.loader;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Supplier;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.memory.TensorStorage;
import tech.kayys.aljabr.safetensor.tensor.SafetensorTensorStorage;
import tech.kayys.aljabr.testing.TensorStorageContract;

/** Applies Aljabr's shared lifecycle contract to Safetensors-backed storage. */
class SafetensorTensorStorageContractTest extends TensorStorageContract {

    @Override
    protected List<? extends Supplier<? extends TensorStorage>> storageFactories() {
        return List.of(this::openStorageWithClosedSessionOwner);
    }

    private TensorStorage openStorageWithClosedSessionOwner() {
        Arena arena = Arena.ofShared();
        byte[] headerBytes = paddedHeader("""
                {"weight":{"dtype":"F32","shape":[16],"data_offsets":[0,64]}}
                """);
        ByteBuffer prefix = ByteBuffer.allocate(Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        prefix.putLong(headerBytes.length);

        MemorySegment file = arena.allocate(Long.BYTES + headerBytes.length + 64L);
        MemorySegment.copy(prefix.array(), 0, file, ValueLayout.JAVA_BYTE, 0, Long.BYTES);
        MemorySegment.copy(headerBytes, 0, file, ValueLayout.JAVA_BYTE, Long.BYTES, headerBytes.length);

        SafetensorHeader header = SafetensorHeaderParser.create(new ObjectMapper())
                .parse(file, Path.of("storage-contract.safetensors"));
        SafetensorLoadResult result = new SafetensorLoadResult(
                Path.of("storage-contract.safetensors"), header, file, arena,
                SafetensorLoadResult.LoadMode.COPY);
        SafetensorShardLoader.SafetensorShardSession session =
                SafetensorShardLoader.SafetensorShardSession.singleFile(result);
        SafetensorTensorStorage storage = SafetensorTensorStorage.open(session, "weight");

        // The storage's session lease must preserve the mapped bytes after the
        // session's initial owner is closed. The contract owns the storage's
        // initial reference and will release it after each test.
        session.close();
        return storage;
    }

    private static byte[] paddedHeader(String json) {
        byte[] unpadded = json.strip().getBytes(StandardCharsets.UTF_8);
        int padding = (Long.BYTES - unpadded.length % Long.BYTES) % Long.BYTES;
        byte[] padded = java.util.Arrays.copyOf(unpadded, unpadded.length + padding);
        java.util.Arrays.fill(padded, unpadded.length, padded.length, (byte) ' ');
        return padded;
    }
}
