package tech.kayys.aljabr.backend.metal.cache;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.cache.KVCacheBufferReadView;
import tech.kayys.aljabr.cache.KVCacheBufferRegion;
import tech.kayys.aljabr.cache.KVCacheLayout;
import tech.kayys.aljabr.cache.KVCacheSession;
import tech.kayys.aljabr.metal.binding.MetalBinding;

class MetalKVCacheStorageTest {
    private static Optional<MetalBinding> availableBinding() {
        if (!MetalBinding.initialize()) return Optional.empty();
        MetalBinding binding = MetalBinding.getInstance();
        binding.init();
        return binding.supportsKVBufferAllocation() ? Optional.of(binding) : Optional.empty();
    }

    @Test
    void sharedMetalBuffersExposeBoundedBorrowedRegions() {
        MetalBinding binding = availableBinding().orElse(null);
        Assumptions.assumeTrue(binding != null, "Requires an available unified-memory Metal device");
        KVCacheLayout layout = KVCacheLayout.uniform(1, 8, 1, 2);
        try (MetalKVCacheStorage storage = new MetalKVCacheStorage(layout, binding)) {
            KVCacheSession session = new KVCacheSession(storage);
            session.write(0, 0, new float[] {1, 2}, 0, new float[] {3, 4}, 0);
            session.commit(1);
            try (KVCacheBufferReadView lease = session.openBufferReadView()) {
                KVCacheBufferRegion region = lease.keyRegion(0);
                assertEquals("metal", region.backendId());
                assertEquals(2, region.elementCount());
                float[] values = MetalKVCacheBufferAccess.withBuffer(lease, region, view ->
                        new float[] {
                                view.readOnlyContents().get(java.lang.foreign.ValueLayout.JAVA_FLOAT, 0),
                                view.readOnlyContents().get(java.lang.foreign.ValueLayout.JAVA_FLOAT, Float.BYTES)
                        });
                assertArrayEquals(new float[] {1, 2}, values);
                assertThrows(IllegalArgumentException.class, () ->
                        MetalKVCacheBufferAccess.withBuffer(lease, region, view -> {
                            view.readOnlyContents().set(java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, 9);
                            return null;
                        }));
            }
        }
    }

    @Test
    void directBorrowedKvAttentionMatchesGroupedQueryReference() {
        MetalBinding binding = availableBinding().orElse(null);
        Assumptions.assumeTrue(binding != null, "Requires an available unified-memory Metal device");

        KVCacheLayout layout = KVCacheLayout.uniform(1, 8, 1, 2);
        try (MetalKVCacheStorage storage = new MetalKVCacheStorage(layout, binding)) {
            KVCacheSession session = new KVCacheSession(storage);
            session.write(0, 0, new float[] {1, 0}, 0, new float[] {10, 0}, 0);
            session.write(0, 1, new float[] {0, 1}, 0, new float[] {0, 20}, 0);
            session.commit(2);

            try (KVCacheBufferReadView lease = session.openBufferReadView();
                    Arena arena = Arena.ofConfined()) {
                float[] query = {1, 0, 0, 1};
                MemorySegment querySegment = arena.allocate((long) query.length * Float.BYTES);
                MemorySegment outputSegment = arena.allocate((long) query.length * Float.BYTES);
                querySegment.copyFrom(MemorySegment.ofArray(query));

                int status = new MetalKVCacheAttentionConsumer(binding).decode(
                        lease, 0, outputSegment, querySegment,
                        2, 0, 1.0f, 0.0f);
                assertEquals(0, status, "Direct borrowed-KV Metal dispatch must complete");

                float[] actual = outputSegment.toArray(ValueLayout.JAVA_FLOAT);
                float w = (float) (1.0 / (1.0 + Math.exp(-1.0)));
                float[] expected = {
                        10.0f * w, 20.0f * (1.0f - w),
                        10.0f * (1.0f - w), 20.0f * w
                };
                org.junit.jupiter.api.Assertions.assertArrayEquals(expected, actual, 1.0e-3f);
            }
        }
    }

    @Test
    void invalidatesBorrowedSegmentAfterCallbackReturns() {
        MetalBinding binding = availableBinding().orElse(null);
        Assumptions.assumeTrue(binding != null, "Requires an available unified-memory Metal device");
        try (MetalKVCacheStorage storage = new MetalKVCacheStorage(
                KVCacheLayout.uniform(1, 4, 1, 2), binding)) {
            KVCacheSession session = new KVCacheSession(storage);
            KVCacheBufferReadView lease = session.openBufferReadView();
            KVCacheBufferRegion region = lease.keyRegion(0);
            AtomicReference<MemorySegment> escaped = new AtomicReference<>();
            MetalKVCacheBufferAccess.withBuffer(lease, region, view -> {
                escaped.set(view.readOnlyContents());
                return null;
            });
            RuntimeException accessFailure = assertThrows(RuntimeException.class, () ->
                    escaped.get().get(ValueLayout.JAVA_FLOAT, 0));
            org.junit.jupiter.api.Assertions.assertTrue(
                    accessFailure instanceof IllegalStateException
                            || accessFailure instanceof IndexOutOfBoundsException,
                    "Escaped callback memory must be inaccessible after its arena closes");            assertThrows(IllegalStateException.class, () ->
                    escaped.get().get(ValueLayout.JAVA_FLOAT, 0));
            lease.close();
        }
    }

    @Test
    void protectsBorrowedPrefixAndRejectsCloseUntilLeaseReleased() {
        MetalBinding binding = availableBinding().orElse(null);
        Assumptions.assumeTrue(binding != null, "Requires an available unified-memory Metal device");
        MetalKVCacheStorage storage = new MetalKVCacheStorage(
                KVCacheLayout.uniform(1, 8, 1, 2), binding);
        KVCacheSession session = new KVCacheSession(storage);
        session.write(0, 0, new float[] {1, 2}, 0, new float[] {3, 4}, 0);
        session.commit(1);
        KVCacheBufferReadView lease = session.openBufferReadView();
        assertThrows(IllegalStateException.class, () ->
                storage.write(0, 0, new float[] {5, 6}, 0, new float[] {7, 8}, 0));
        storage.write(0, 1, new float[] {5, 6}, 0, new float[] {7, 8}, 0);
        assertThrows(IllegalStateException.class, storage::close);
        lease.close();
        storage.close();
        assertThrows(IllegalStateException.class, () -> storage.readKey(0, 0, new float[2], 0));
    }
}
