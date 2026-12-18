package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.memory.HostAccessibleStorage;
import tech.kayys.aljabr.core.memory.TensorStorage;

class CpuBackendAllocatorTest {

    @Test
    void rejectsAndReleasesNonHostAccessibleStorage() {
        AtomicInteger releases = new AtomicInteger();
        CpuBackend backend = new CpuBackend(null, CpuBackend.PoolOwnership.BORROWED, size -> new TensorStorage() {
            @Override public long sizeBytes() { return size; }
            @Override public void retain() { }
            @Override public void release() { releases.incrementAndGet(); }
        });

        assertThrows(IllegalArgumentException.class, () -> backend.allocateStorage(Float.BYTES));
        assertEquals(1, releases.get());
    }

    @Test
    void rejectsAndReleasesUndersizedHostStorage() {
        AtomicInteger releases = new AtomicInteger();
        CpuBackend backend = new CpuBackend(null, CpuBackend.PoolOwnership.BORROWED,
                size -> new TrackingHostStorage(size - 1, releases));

        IllegalStateException failure = assertThrows(
                IllegalStateException.class, () -> backend.allocateStorage(Float.BYTES));

        assertEquals(1, releases.get());
        org.junit.jupiter.api.Assertions.assertTrue(failure.getMessage().contains("bytes"));
    }

    private static final class TrackingHostStorage implements HostAccessibleStorage {
        private final Arena arena = Arena.ofShared();
        private final MemorySegment segment;
        private final AtomicInteger releases;

        private TrackingHostStorage(long sizeBytes, AtomicInteger releases) {
            this.segment = arena.allocate(sizeBytes);
            this.releases = releases;
        }

        @Override public MemorySegment segment() { return segment; }
        @Override public long sizeBytes() { return segment.byteSize(); }
        @Override public void retain() { throw new UnsupportedOperationException("not needed"); }
        @Override public void release() {
            releases.incrementAndGet();
            arena.close();
        }
    }
}
