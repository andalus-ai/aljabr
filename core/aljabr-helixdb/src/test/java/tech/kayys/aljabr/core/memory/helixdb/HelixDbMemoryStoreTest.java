package tech.kayys.aljabr.core.memory.helixdb;

import org.junit.jupiter.api.Test;
<<<<<<< HEAD
import org.junit.jupiter.api.io.TempDir;
import tech.kayys.aljabr.core.memory.ManagedArena;
=======
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.io.TempDir;
import java.lang.foreign.Arena;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class HelixDbMemoryStoreTest {

    @Test
    void testZeroCopyGet(@TempDir Path tempDir) {
        try (HelixDbMemoryStore store = new HelixDbMemoryStore(tempDir.toString())) {
            byte[] key = "test-key-helix".getBytes();

<<<<<<< HEAD
            try (ManagedArena arena = ManagedArena.create()) {
=======
            try (Arena arena = Arena.ofConfined()) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
                // Prepare some data
                MemorySegment input = arena.allocate(150);
                for (int i = 0; i < 150; i++) {
                    input.set(ValueLayout.JAVA_BYTE, i, (byte) (i * 2));
                }

                // Put
                store.put(key, input);

                // Get Zero Copy
<<<<<<< HEAD
                Optional<MemorySegment> outputOpt = store.getZeroCopy(key, 150, arena.raw());
=======
                Optional<MemorySegment> outputOpt = store.getZeroCopy(key, 150, arena);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
                assertTrue(outputOpt.isPresent());

                MemorySegment output = outputOpt.get();
                assertEquals(150, output.byteSize());

                // Verify byte values — this should be a pointer into HelixDB's storage,
                // not a copy into the caller's arena.
                for (int i = 0; i < 150; i++) {
                    assertEquals((byte) (i * 2), output.get(ValueLayout.JAVA_BYTE, i),
                            "Mismatch at index " + i);
                }
            }
        }
    }

    @Test
    void testOverwriteAndDelete(@TempDir Path tempDir) {
        try (HelixDbMemoryStore store = new HelixDbMemoryStore(tempDir.toString());
<<<<<<< HEAD
                ManagedArena arena = ManagedArena.create()) {
=======
                Arena arena = Arena.ofConfined()) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

            byte[] key = "mykey".getBytes();

            MemorySegment v1 = arena.allocate(4);
            v1.set(ValueLayout.JAVA_INT, 0, 0xDEAD);
            store.put(key, v1);

            MemorySegment v2 = arena.allocate(4);
            v2.set(ValueLayout.JAVA_INT, 0, 0xBEEF);
            store.put(key, v2);

<<<<<<< HEAD
            Optional<MemorySegment> result = store.getZeroCopy(key, 4, arena.raw());
=======
            Optional<MemorySegment> result = store.getZeroCopy(key, 4, arena);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
            assertTrue(result.isPresent());
            assertEquals(0xBEEF, result.get().get(ValueLayout.JAVA_INT, 0));

            // Delete
            store.delete(key);
<<<<<<< HEAD
            Optional<MemorySegment> afterDelete = store.getZeroCopy(key, 4, arena.raw());
=======
            Optional<MemorySegment> afterDelete = store.getZeroCopy(key, 4, arena);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
            assertTrue(afterDelete.isEmpty());

            // Stats: deletedBytes should be non-zero
            assertTrue(store.deletedBytes() > 0);
        }
    }

    @Test
    void testCompactionReclaimsMemory(@TempDir Path tempDir) {
        HelixDbMemoryStore.Config cfg = HelixDbMemoryStore.Config.builder()
                .maxStorageMiB(1L) // 1 MiB — tiny; compaction should trigger quickly
                .build();

        try (HelixDbMemoryStore store = new HelixDbMemoryStore(tempDir.toString(), cfg);
<<<<<<< HEAD
                ManagedArena arena = ManagedArena.create()) {
=======
                Arena arena = Arena.ofConfined()) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

            byte[] data = new byte[1024 * 512]; // 512 KiB

            // Write key A and key B — each 512 KiB, total 1 MiB
            MemorySegment segA = arena.allocate(data.length);
            store.put("A".getBytes(), segA);

            MemorySegment segB = arena.allocate(data.length);
            store.put("B".getBytes(), segB);

            // Delete A — half the storage is now dead
            store.delete("A".getBytes());
            assertTrue(store.deletedBytes() > 0, "should track deleted bytes");

            // Force flush/compact
            store.flush();

            // After compaction, deletedBytes should be 0
            assertEquals(0, store.deletedBytes(),
                    "compaction should reset deletedBytes to 0");

            // B should still be readable
            Optional<MemorySegment> bResult = store.getZeroCopy(
<<<<<<< HEAD
                    "B".getBytes(), data.length, arena.raw());
=======
                    "B".getBytes(), data.length, arena);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
            assertTrue(bResult.isPresent(), "Key B should survive compaction");

            // A should be gone
            Optional<MemorySegment> aResult = store.getZeroCopy(
<<<<<<< HEAD
                    "A".getBytes(), data.length, arena.raw());
=======
                    "A".getBytes(), data.length, arena);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
            assertTrue(aResult.isEmpty(), "Key A should not survive compaction after delete");

            System.out.println("After compaction: " + store.stats());
        }
    }

<<<<<<< HEAD
    @Test
    void testStats(@TempDir Path tempDir) {
        try (HelixDbMemoryStore store = new HelixDbMemoryStore(tempDir.toString());
                ManagedArena arena = ManagedArena.create()) {
=======

    @Test
    void borrowPinsStorageUntilLeaseIsClosed(@TempDir Path tempDir) throws Exception {
        try (HelixDbMemoryStore store = new HelixDbMemoryStore(tempDir.toString());
                Arena inputArena = Arena.ofConfined()) {
            byte[] key = "leased-value".getBytes();
            MemorySegment input = inputArena.allocate(8);
            input.set(ValueLayout.JAVA_LONG, 0, 0x1020304050607080L);
            store.put(key, input);

            var lease = store.borrow(key).orElseThrow();
            assertEquals(8, lease.segment().byteSize());
            assertEquals(0x1020304050607080L,
                    lease.segment().get(ValueLayout.JAVA_LONG, 0));

            CountDownLatch flushStarted = new CountDownLatch(1);
            CountDownLatch flushFinished = new CountDownLatch(1);
            Thread compactor = new Thread(() -> {
                flushStarted.countDown();
                store.flush();
                flushFinished.countDown();
            });
            compactor.start();

            assertTrue(flushStarted.await(1, TimeUnit.SECONDS));
            assertFalse(flushFinished.await(100, TimeUnit.MILLISECONDS),
                    "compaction must wait while a lease is open");
            assertEquals(0x1020304050607080L,
                    lease.segment().get(ValueLayout.JAVA_LONG, 0));

            lease.close();
            assertTrue(flushFinished.await(2, TimeUnit.SECONDS),
                    "compaction should proceed after the lease closes");
            assertTrue(lease.isClosed());
            assertThrows(IllegalStateException.class, lease::segment);
            compactor.join();
        }
    }

    @Test
    void zeroExpectedSizeReturnsWholeLegacyValue(@TempDir Path tempDir) {
        try (HelixDbMemoryStore store = new HelixDbMemoryStore(tempDir.toString());
                Arena arena = Arena.ofConfined()) {
            MemorySegment input = arena.allocate(32);
            store.put("whole-value".getBytes(), input);

            MemorySegment output = store.getZeroCopy("whole-value".getBytes(), 0, arena).orElseThrow();
            assertEquals(32, output.byteSize());
        }
    }

    @Test
    void testStats(@TempDir Path tempDir) {
        try (HelixDbMemoryStore store = new HelixDbMemoryStore(tempDir.toString());
                Arena arena = Arena.ofConfined()) {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

            MemorySegment seg = arena.allocate(1024);
            store.put("stats-key".getBytes(), seg);

            String stats = store.stats();
            assertTrue(stats.contains("entries=1"), stats);
            assertTrue(stats.contains("live="), stats);
            System.out.println("Stats: " + stats);
        }
    }
}
