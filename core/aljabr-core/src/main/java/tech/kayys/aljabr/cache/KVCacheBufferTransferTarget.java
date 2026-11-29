package tech.kayys.aljabr.cache;

import java.util.Objects;

/**
 * Explicit destination requirements for a KV buffer transfer.
 *
 * <p>The target describes where and how the destination must be allocated.
 * It does not request element conversion: transfers preserve the source
 * element encoding and logical K/V layouts.</p>
 */
public record KVCacheBufferTransferTarget(
        String backendId,
        KVCacheMemoryDomain memoryDomain,
        String deviceId,
        KVCacheElementType elementType) {

    public KVCacheBufferTransferTarget {
        Objects.requireNonNull(backendId, "backendId");
        Objects.requireNonNull(memoryDomain, "memoryDomain");
        Objects.requireNonNull(deviceId, "deviceId");
        Objects.requireNonNull(elementType, "elementType");
        if (backendId.isBlank()) {
            throw new IllegalArgumentException("backendId must not be blank");
        }
        if (memoryDomain == KVCacheMemoryDomain.DEVICE && deviceId.isBlank()) {
            throw new IllegalArgumentException("Device targets require a deviceId");
        }
        if (memoryDomain != KVCacheMemoryDomain.DEVICE && !deviceId.isBlank()) {
            throw new IllegalArgumentException("Host targets must not specify a deviceId");
        }
    }
}
