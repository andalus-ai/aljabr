package tech.kayys.aljabr.cache;

import java.math.BigInteger;
import java.util.Objects;

/**
 * Advisory route and performance profile for one transfer service.
 *
 * <p>Providers may publish one profile per route. The profile describes
 * compatible source/destination characteristics and conservative alignment
 * and concurrency constraints. Estimated costs are planning hints, not
 * latency guarantees; {@code supports} remains the authoritative runtime
 * compatibility check.</p>
 */
public record KVCacheBufferTransferCapabilities(
        String sourceBackendId,
        KVCacheMemoryDomain sourceMemoryDomain,
        String destinationBackendId,
        KVCacheMemoryDomain destinationMemoryDomain,
        String destinationDeviceId,
        KVCacheElementType elementType,
        long minimumAlignmentBytes,
        long preferredAlignmentBytes,
        int maximumConcurrentTransfers,
        long estimatedSetupNanos,
        long estimatedBytesPerSecond) {

    public KVCacheBufferTransferCapabilities {
        Objects.requireNonNull(sourceBackendId, "sourceBackendId");
        Objects.requireNonNull(sourceMemoryDomain, "sourceMemoryDomain");
        Objects.requireNonNull(destinationBackendId, "destinationBackendId");
        Objects.requireNonNull(destinationMemoryDomain, "destinationMemoryDomain");
        Objects.requireNonNull(destinationDeviceId, "destinationDeviceId");
        Objects.requireNonNull(elementType, "elementType");
        if (sourceBackendId.isBlank() || destinationBackendId.isBlank()) {
            throw new IllegalArgumentException("Backend identifiers must not be blank");
        }
        if (destinationMemoryDomain == KVCacheMemoryDomain.DEVICE
                && destinationDeviceId.isBlank()) {
            throw new IllegalArgumentException("Device route profiles require a device identity");
        }
        if (destinationMemoryDomain != KVCacheMemoryDomain.DEVICE
                && !destinationDeviceId.isBlank()) {
            throw new IllegalArgumentException("Host route profiles must not specify a device identity");
        }
        if (minimumAlignmentBytes <= 0 || preferredAlignmentBytes < minimumAlignmentBytes
                || preferredAlignmentBytes % minimumAlignmentBytes != 0) {
            throw new IllegalArgumentException("Invalid transfer alignment constraints");
        }
        if (maximumConcurrentTransfers <= 0) {
            throw new IllegalArgumentException("maximumConcurrentTransfers must be positive");
        }
        if (estimatedSetupNanos < 0 || estimatedBytesPerSecond < 0) {
            throw new IllegalArgumentException("Estimated transfer costs must not be negative");
        }
    }

    /** True when both source regions and the requested destination fit this route profile. */
    public boolean matches(KVCacheBufferReadView source, int layer,
            KVCacheBufferTransferTarget target) {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(target, "target");
        KVCacheBufferRegion key = source.keyRegion(layer);
        KVCacheBufferRegion value = source.valueRegion(layer);
        return key.backendId().equals(sourceBackendId)
                && value.backendId().equals(sourceBackendId)
                && key.memoryDomain() == sourceMemoryDomain
                && value.memoryDomain() == sourceMemoryDomain
                && key.elementType() == elementType
                && value.elementType() == elementType
                && target.backendId().equals(destinationBackendId)
                && target.memoryDomain() == destinationMemoryDomain
                && target.elementType() == elementType
                && (destinationDeviceId.isEmpty()
                    || destinationDeviceId.equals(target.deviceId()))
                && aligned(key) && aligned(value);
    }

    /** Estimated end-to-end duration for the supplied K+V byte count. */
    public long estimateNanos(long bytes) {
        if (bytes < 0) throw new IllegalArgumentException("bytes must not be negative");
        if (estimatedBytesPerSecond == 0 || bytes == 0) return estimatedSetupNanos;
        BigInteger transferNanos = BigInteger.valueOf(bytes)
                .multiply(BigInteger.valueOf(1_000_000_000L))
                .divide(BigInteger.valueOf(estimatedBytesPerSecond));
        BigInteger total = BigInteger.valueOf(estimatedSetupNanos).add(transferNanos);
        return total.compareTo(BigInteger.valueOf(Long.MAX_VALUE)) > 0
                ? Long.MAX_VALUE : total.longValueExact();
    }

    private boolean aligned(KVCacheBufferRegion region) {
        return region.byteOffset() % minimumAlignmentBytes == 0
                && region.byteLength() % minimumAlignmentBytes == 0;
    }
}
