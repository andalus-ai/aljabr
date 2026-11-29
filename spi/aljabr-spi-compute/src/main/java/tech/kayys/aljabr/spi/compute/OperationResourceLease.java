package tech.kayys.aljabr.spi.compute;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

import tech.kayys.aljabr.core.memory.TensorStorage;

/**
 * Holds independent references to storage used by one in-flight operation.
 *
 * <p>The lease is deliberately separate from tensor ownership and execution
 * completion. Acquire it before submitting work; close it only after the
 * operation can no longer access the retained storage. Repeated close calls
 * are harmless.</p>
 */
public final class OperationResourceLease implements AutoCloseable {

    private final List<TensorStorage> retained;
    private final AtomicBoolean closed = new AtomicBoolean();

    private OperationResourceLease(List<TensorStorage> retained) {
        this.retained = List.copyOf(retained);
    }

    /**
     * Retains each distinct storage object by identity. If any retain fails,
     * all references acquired by this method are rolled back before failure
     * is propagated.
     */
    public static OperationResourceLease acquire(Collection<? extends TensorStorage> storages) {
        Objects.requireNonNull(storages, "storages");
        Set<TensorStorage> unique = Collections.newSetFromMap(new IdentityHashMap<>());
        List<TensorStorage> retained = new ArrayList<>();
        try {
            for (TensorStorage storage : storages) {
                Objects.requireNonNull(storage, "storage");
                if (unique.add(storage)) {
                    storage.retain();
                    retained.add(storage);
                }
            }
            return new OperationResourceLease(retained);
        } catch (RuntimeException | Error failure) {
            releaseAll(retained, failure);
            throw failure;
        }
    }

    /** Number of distinct storage objects retained by this lease. */
    public int resourceCount() {
        return retained.size();
    }

    /** Whether this lease has relinquished its retained references. */
    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        RuntimeException failure = null;
        for (int i = retained.size() - 1; i >= 0; i--) {
            try {
                retained.get(i).release();
            } catch (RuntimeException releaseFailure) {
                if (failure == null) {
                    failure = new IllegalStateException("Unable to release all operation resources");
                }
                failure.addSuppressed(releaseFailure);
            }
        }
        if (failure != null) {
            throw failure;
        }
    }

    private static void releaseAll(List<TensorStorage> storages, Throwable primaryFailure) {
        for (int i = storages.size() - 1; i >= 0; i--) {
            try {
                storages.get(i).release();
            } catch (RuntimeException | Error cleanupFailure) {
                primaryFailure.addSuppressed(cleanupFailure);
            }
        }
    }
}
