package tech.kayys.aljabr.cache;

import java.util.Optional;
import java.util.concurrent.CompletionStage;

/**
 * Optional SPI for explicitly moving borrowed KV regions to another backend
 * or memory domain.
 *
 * <p>Implementations must honor {@link KVCacheBufferReadView#readiness()}
 * before reading source data. They must not silently convert element
 * encodings or logical layouts. Both K and V regions are transferred for the
 * requested layer, and the target element type must match both source regions.
 * The returned stage completes successfully only after destination writes
 * are visible to consumers. The resulting transfer owns the destination
 * allocation until it is closed.</p>
 *
 * <p>The caller must keep {@code source} open until the returned stage
 * completes, whether successfully or exceptionally. The service must not
 * retain the source view after completion. A failed stage must release any
 * partially allocated destination resources.</p>
 *
 * <p>This SPI is optional. A consumer that can directly borrow compatible
 * regions should continue to use the direct path; this service is never
 * invoked implicitly by compatibility validation.</p>
 */
public interface KVCacheBufferTransferService {

    /**
     * Reports whether this implementation can transfer the specified layer
     * to the requested destination. This method must not allocate resources.
     */
    boolean supports(
            KVCacheBufferReadView source,
            int layer,
            KVCacheBufferTransferTarget target);

    /**
     * Optional advisory capability profile for this exact source/layer/target
     * route. Providers may return empty when they cannot publish reliable
     * route constraints or estimates. This method must not allocate resources.
     *
     * <p>The profile does not replace {@link #supports}; callers must still
     * use that method as the authoritative compatibility check.</p>
     */
    default Optional<KVCacheBufferTransferCapabilities> capabilities(
            KVCacheBufferReadView source,
            int layer,
            KVCacheBufferTransferTarget target) {
        return Optional.empty();
    }

    /**
     * Transfers both K and V regions for one layer.
     *
     * @param source active borrowed source view; caller keeps it open until
     *        the returned stage completes
     * @param layer layer whose K/V regions are transferred
     * @param target destination backend, memory domain, device, and encoding;
     *        element type must equal the source K and V element types
     * @return stage yielding an owning transfer after source readiness has
     *         been honored and destination writes are visible; failures must
     *         release partial destination allocations
     */
    CompletionStage<KVCacheBufferTransfer> transfer(
            KVCacheBufferReadView source,
            int layer,
            KVCacheBufferTransferTarget target);
}
