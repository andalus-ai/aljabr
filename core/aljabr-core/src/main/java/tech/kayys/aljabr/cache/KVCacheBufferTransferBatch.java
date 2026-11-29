package tech.kayys.aljabr.cache;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Owns the successful per-layer transfers produced by a batch operation.
 *
 * <p>The batch does not own the source view. Each destination view remains
 * valid until this batch is closed. Closing the batch closes all layer
 * transfers in reverse acquisition order.</p>
 */
public final class KVCacheBufferTransferBatch implements AutoCloseable {
    private final Map<Integer, KVCacheBufferTransfer> transfers;
    private boolean closed;

    KVCacheBufferTransferBatch(Map<Integer, KVCacheBufferTransfer> transfers) {
        Objects.requireNonNull(transfers, "transfers");
        this.transfers = Collections.unmodifiableMap(new LinkedHashMap<>(transfers));
    }

    /** Requested layer indices in transfer order. */
    public List<Integer> layers() {
        return List.copyOf(transfers.keySet());
    }

    /** Returns the owning transfer for a requested layer. */
    public synchronized KVCacheBufferTransfer transfer(int layer) {
        ensureOpen();
        KVCacheBufferTransfer transfer = transfers.get(layer);
        if (transfer == null) {
            throw new IllegalArgumentException("Layer was not included in this transfer batch: " + layer);
        }
        return transfer;
    }

    /** Returns the destination view for a requested layer. */
    public KVCacheBufferReadView destinationView(int layer) {
        return transfer(layer).destinationView();
    }

    /** Total K+V bytes reported by all layer transfers. */
    public long bytesTransferred() {
        long total = 0;
        for (KVCacheBufferTransfer transfer : transfers.values()) {
            total = Math.addExact(total, transfer.metadata().bytesTransferred());
        }
        return total;
    }

    @Override
    public synchronized void close() {
        if (closed) return;
        closed = true;
        RuntimeException failure = null;
        List<KVCacheBufferTransfer> acquired = new ArrayList<>(transfers.values());
        for (int i = acquired.size() - 1; i >= 0; i--) {
            try {
                acquired.get(i).close();
            } catch (RuntimeException closeFailure) {
                if (failure == null) failure = new RuntimeException(
                        "One or more KV transfer resources failed to close");
                failure.addSuppressed(closeFailure);
            }
        }
        if (failure != null) throw failure;
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("KV transfer batch is closed");
    }
}
