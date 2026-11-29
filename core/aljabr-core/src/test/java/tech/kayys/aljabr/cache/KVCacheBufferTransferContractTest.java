package tech.kayys.aljabr.cache;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class KVCacheBufferTransferContractTest {

    @Test
    void acceptsHostAndDeviceTargetsWithValidIdentity() {
        KVCacheBufferTransferTarget host = new KVCacheBufferTransferTarget(
                "cpu", KVCacheMemoryDomain.HOST_NATIVE, "", KVCacheElementType.FLOAT16);
        KVCacheBufferTransferTarget device = new KVCacheBufferTransferTarget(
                "metal", KVCacheMemoryDomain.DEVICE, "Apple GPU 0", KVCacheElementType.FLOAT16);

        assertEquals("cpu", host.backendId());
        assertEquals("Apple GPU 0", device.deviceId());
    }

    @Test
    void rejectsDeviceTargetWithoutExactDeviceIdentity() {
        assertThrows(IllegalArgumentException.class, () ->
                new KVCacheBufferTransferTarget(
                        "metal", KVCacheMemoryDomain.DEVICE, "", KVCacheElementType.FLOAT32));
    }

    @Test
    void rejectsHostTargetWithDeviceIdentity() {
        assertThrows(IllegalArgumentException.class, () ->
                new KVCacheBufferTransferTarget(
                        "cpu", KVCacheMemoryDomain.HOST_HEAP, "GPU 0", KVCacheElementType.FLOAT32));
    }

    @Test
    void reportsExactTransferCostAndRoute() {
        KVCacheBufferTransferMetadata metadata = new KVCacheBufferTransferMetadata(
                KVCacheBufferTransferKind.HOST_DEVICE_COPY, 4096, "cpu", "metal");

        assertEquals(4096, metadata.bytesTransferred());
        assertEquals("cpu", metadata.sourceBackendId());
        assertEquals("metal", metadata.destinationBackendId());
    }

    @Test
    void rejectsNegativeTransferCost() {
        assertThrows(IllegalArgumentException.class, () ->
                new KVCacheBufferTransferMetadata(
                        KVCacheBufferTransferKind.HOST_COPY, -1, "cpu", "cpu"));
    }
}
