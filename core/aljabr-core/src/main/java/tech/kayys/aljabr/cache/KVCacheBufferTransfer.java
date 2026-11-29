package tech.kayys.aljabr.cache;

/**
 * Owns the destination allocation produced by an explicit KV buffer transfer.
 *
 * <p>The destination view remains valid until this transfer is closed.
 * Closing is idempotent and releases the destination resource owned by the
 * transfer. Callers must not close or retain the destination view separately.
 * A transfer is complete and its destination is ready for consumption when
 * the service's returned completion stage completes successfully.</p>
 */
public interface KVCacheBufferTransfer extends AutoCloseable {

    /** Destination regions and logical layouts, owned by this transfer. */
    KVCacheBufferReadView destinationView();

    /** Physical transfer route and exact byte cost. */
    KVCacheBufferTransferMetadata metadata();

    /** Releases the destination view and its transfer-owned allocation. */
    @Override
    void close();
}
