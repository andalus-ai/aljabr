package tech.kayys.aljabr.backend.metal.cache;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.ValueLayout;
import java.util.List;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.cache.KVCacheBufferReadView;
import tech.kayys.aljabr.cache.KVCacheBufferTransfer;
import tech.kayys.aljabr.cache.KVCacheBufferTransferPlanner;
import tech.kayys.aljabr.cache.KVCacheBufferTransferKind;
import tech.kayys.aljabr.cache.KVCacheBufferTransferTarget;
import tech.kayys.aljabr.cache.KVCacheElementType;
import tech.kayys.aljabr.cache.KVCacheLayout;
import tech.kayys.aljabr.cache.KVCacheMemoryDomain;
import tech.kayys.aljabr.cache.KVCacheSession;
import tech.kayys.aljabr.cache.NativeKVCacheStorage;
import tech.kayys.aljabr.metal.binding.MetalBinding;

class MetalNativeKVCacheBufferTransferServiceTest {

    @Test
    void transfersCommittedNativePrefixIntoOwnedMetalBuffers() {
        Assumptions.assumeTrue(MetalBinding.initialize(), "Metal native bridge is unavailable");
        MetalBinding binding = MetalBinding.getInstance();
        binding.init();
        Assumptions.assumeTrue(binding.isRuntimeActive()
                && binding.supportsKVBufferAllocation(),
                "Metal KV buffer allocation is unavailable");

        KVCacheLayout layout = new KVCacheLayout(4, new int[] {2}, new int[] {2});
        float[] expectedKeys = {1, 2, 3, 4, 5, 6, 7, 8};
        float[] expectedValues = {-1, -2, -3, -4, -5, -6, -7, -8};

        try (NativeKVCacheStorage storage = new NativeKVCacheStorage(layout)) {
            KVCacheSession session = new KVCacheSession(storage);
            session.writeRange(0, 0, 2, expectedKeys, 0, expectedValues, 0);
            session.commit(2);

            try (KVCacheBufferReadView source = session.openBufferReadView()) {
                MetalNativeKVCacheBufferTransferService service =
                        new MetalNativeKVCacheBufferTransferService(binding);
                KVCacheBufferTransferTarget target = new KVCacheBufferTransferTarget(
                        "metal", KVCacheMemoryDomain.DEVICE, binding.deviceName(),
                        KVCacheElementType.FLOAT32);

                org.junit.jupiter.api.Assertions.assertTrue(service.supports(source, 0, target));
                var capabilities = service.capabilities(source, 0, target).orElseThrow();
                assertEquals("cpu", capabilities.sourceBackendId());
                assertEquals(KVCacheMemoryDomain.HOST_NATIVE, capabilities.sourceMemoryDomain());
                assertEquals("metal", capabilities.destinationBackendId());
                assertEquals(binding.deviceName(), capabilities.destinationDeviceId());
                assertEquals(Float.BYTES, capabilities.minimumAlignmentBytes());
                assertEquals(0L, capabilities.estimatedBytesPerSecond(),
                        "Unmeasured device throughput must remain unknown");
                var plan = KVCacheBufferTransferPlanner.plan(source, 0, target,
                        List.of(service)).orElseThrow();
                assertEquals(service, plan.service());
                assertEquals(0L, plan.estimatedDurationNanos(),
                        "Unknown transfer costs must not be presented as measured latency");

                var calibratedProfile = new MetalKVCacheTransferCostProfile(
                        binding.deviceName(), 2_000L, 8_000_000_000L, 36);
                var calibratedService = new MetalNativeKVCacheBufferTransferService(
                        binding, calibratedProfile);
                var calibratedCapabilities = calibratedService.capabilities(
                        source, 0, target).orElseThrow();
                assertEquals(2_000L, calibratedCapabilities.estimatedSetupNanos());
                assertEquals(8_000_000_000L, calibratedCapabilities.estimatedBytesPerSecond());
                var calibratedPlan = KVCacheBufferTransferPlanner.plan(source, 0, target,
                        List.of(calibratedService)).orElseThrow();
                assertTrue(calibratedPlan.estimatedDurationNanos() > 2_000L);

                var otherDeviceService = new MetalNativeKVCacheBufferTransferService(
                        binding, new MetalKVCacheTransferCostProfile(
                                "different-device", 99_000L, 1L, 36));
                var otherDeviceCapabilities = otherDeviceService.capabilities(
                        source, 0, target).orElseThrow();
                assertEquals(0L, otherDeviceCapabilities.estimatedSetupNanos());
                assertEquals(0L, otherDeviceCapabilities.estimatedBytesPerSecond());
                try (KVCacheBufferTransfer transfer =
                             service.transfer(source, 0, target).toCompletableFuture().join()) {
                    KVCacheBufferReadView destination = transfer.destinationView();
                    destination.readiness().toCompletableFuture().join();

                    assertEquals(2, destination.visibleSequenceLength());
                    assertEquals(KVCacheBufferTransferKind.HOST_DEVICE_COPY,
                            transfer.metadata().kind());
                    assertEquals((long) (expectedKeys.length + expectedValues.length) * Float.BYTES,
                            transfer.metadata().bytesTransferred());

                    assertArrayEquals(expectedKeys,
                            MetalKVCacheBufferAccess.withBuffer(destination,
                                    destination.keyRegion(0),
                                    view -> view.readOnlyContents().toArray(ValueLayout.JAVA_FLOAT)));
                    assertArrayEquals(expectedValues,
                            MetalKVCacheBufferAccess.withBuffer(destination,
                                    destination.valueRegion(0),
                                    view -> view.readOnlyContents().toArray(ValueLayout.JAVA_FLOAT)));
                }
            }
        }
    }

    @Test
    void rejectsUseOfDestinationAfterTransferClose() {
        Assumptions.assumeTrue(MetalBinding.initialize(), "Metal native bridge is unavailable");
        MetalBinding binding = MetalBinding.getInstance();
        binding.init();
        Assumptions.assumeTrue(binding.isRuntimeActive()
                && binding.supportsKVBufferAllocation(),
                "Metal KV buffer allocation is unavailable");

        KVCacheLayout layout = new KVCacheLayout(2, new int[] {1}, new int[] {2});
        try (NativeKVCacheStorage storage = new NativeKVCacheStorage(layout)) {
            KVCacheSession session = new KVCacheSession(storage);
            session.write(0, 0, new float[] {1, 2}, 0, new float[] {3, 4}, 0);
            session.commit(1);
            try (KVCacheBufferReadView source = session.openBufferReadView()) {
                MetalNativeKVCacheBufferTransferService service =
                        new MetalNativeKVCacheBufferTransferService(binding);
                KVCacheBufferTransferTarget target = new KVCacheBufferTransferTarget(
                        "metal", KVCacheMemoryDomain.DEVICE, binding.deviceName(),
                        KVCacheElementType.FLOAT32);
                KVCacheBufferTransfer transfer =
                        service.transfer(source, 0, target).toCompletableFuture().join();
                KVCacheBufferReadView destination = transfer.destinationView();
                transfer.close();
                assertThrows(IllegalStateException.class, destination::visibleSequenceLength);
                assertThrows(IllegalStateException.class, transfer::destinationView);
            }
        }
    }
}
