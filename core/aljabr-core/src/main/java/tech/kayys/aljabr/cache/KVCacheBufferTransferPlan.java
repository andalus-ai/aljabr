package tech.kayys.aljabr.cache;

import java.util.Objects;

/** Selected transfer service and advisory cost for one layer. */
public record KVCacheBufferTransferPlan(
        KVCacheBufferTransferService service,
        KVCacheBufferTransferCapabilities capabilities,
        long estimatedDurationNanos) {

    public KVCacheBufferTransferPlan {
        Objects.requireNonNull(service, "service");
        Objects.requireNonNull(capabilities, "capabilities");
        if (estimatedDurationNanos < 0) {
            throw new IllegalArgumentException("estimatedDurationNanos must not be negative");
        }
    }
}
