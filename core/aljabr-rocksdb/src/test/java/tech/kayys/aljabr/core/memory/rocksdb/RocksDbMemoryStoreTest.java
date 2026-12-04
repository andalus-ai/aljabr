package tech.kayys.aljabr.core.memory.rocksdb;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
<<<<<<< HEAD
import tech.kayys.aljabr.core.memory.ManagedArena;
=======
import java.lang.foreign.Arena;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RocksDbMemoryStoreTest {

    @Test
    void testZeroCopyGet(@TempDir Path tempDir) {
        try (RocksDbMemoryStore store = new RocksDbMemoryStore(tempDir.toString())) {
            byte[] key = "test-key".getBytes();

<<<<<<< HEAD
            try (ManagedArena arena = ManagedArena.create()) {
=======
            try (Arena arena = Arena.ofConfined()) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
                // Prepare some data
                MemorySegment input = arena.allocate(100);
                for (int i = 0; i < 100; i++) {
                    input.set(ValueLayout.JAVA_BYTE, i, (byte) i);
                }

                // Put
                store.put(key, input);

                // Get Zero Copy
<<<<<<< HEAD
                Optional<MemorySegment> outputOpt = store.getZeroCopy(key, 100, arena.raw());
=======
                Optional<MemorySegment> outputOpt = store.getZeroCopy(key, 100, arena);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
                assertTrue(outputOpt.isPresent());

                MemorySegment output = outputOpt.get();
                assertEquals(100, output.byteSize());

                // Verify
                for (int i = 0; i < 100; i++) {
                    assertEquals((byte) i, output.get(ValueLayout.JAVA_BYTE, i));
                }
            }
        }
    }
}
