package tech.kayys.aljabr.cache;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionStage;

/**
 * A sequential multi-layer transfer operation.
 *
 * <p>Cancellation is cooperative: an in-flight provider stage is allowed to
 * settle, and any transfer it produces is closed. The completion stage does
 * not finish until the operation has stopped using the source view. Therefore
 * the caller must keep the source open until {@link #completion()} completes,
 * including after requesting cancellation.</p>
 */
public final class KVCacheBufferTransferOperation {
    private final KVCacheBufferReadView source;
    private final KVCacheBufferTransferService service;
    private final KVCacheBufferTransferTarget target;
    private final List<Integer> layers;
    private final Map<Integer, KVCacheBufferTransfer> acquired = new LinkedHashMap<>();
    private final CompletableFuture<KVCacheBufferTransferBatch> completion = new CompletableFuture<>();
    private volatile boolean cancellationRequested;
    private boolean started;

    KVCacheBufferTransferOperation(KVCacheBufferReadView source,
            KVCacheBufferTransferService service, KVCacheBufferTransferTarget target,
            List<Integer> layers) {
        this.source = Objects.requireNonNull(source, "source");
        this.service = Objects.requireNonNull(service, "service");
        this.target = Objects.requireNonNull(target, "target");
        this.layers = List.copyOf(layers);
    }

    void start() {
        synchronized (this) {
            if (started) throw new IllegalStateException("Transfer operation already started");
            started = true;
        }
        transferNext(0);
    }

    /** Completes with an owning batch, or exceptionally after cleanup. */
    public CompletionStage<KVCacheBufferTransferBatch> completion() {
        return completion;
    }

    /**
     * Requests cancellation. It is safe to call repeatedly.
     *
     * <p>Provider stages are not assumed to be cancellable. This method never
     * claims that native work has stopped; observe {@link #completion()} to
     * know when the operation has relinquished the source view.</p>
     */
    public void cancel() {
        cancellationRequested = true;
        if (layers.isEmpty()) finishCancelled();
    }

    private void transferNext(int index) {
        if (cancellationRequested) {
            finishCancelled();
            return;
        }
        if (index == layers.size()) {
            completion.complete(new KVCacheBufferTransferBatch(acquired));
            return;
        }

        int layer = layers.get(index);
        final CompletionStage<KVCacheBufferTransfer> stage;
        try {
            stage = Objects.requireNonNull(service.transfer(source, layer, target),
                    "Transfer service returned a null completion stage");
        } catch (Throwable failure) {
            finishFailure(failure);
            return;
        }

        stage.whenComplete((transfer, failure) -> {
            if (failure != null) {
                finishFailure(unwrap(failure));
                return;
            }
            if (transfer == null) {
                finishFailure(new IllegalStateException(
                        "Transfer service completed with a null transfer for layer " + layer));
                return;
            }
            if (cancellationRequested) {
                CancellationException cancelled =
                        new CancellationException("KV cache transfer batch was cancelled");
                try {
                    transfer.close();
                } catch (RuntimeException closeFailure) {
                    cancelled.addSuppressed(closeFailure);
                }
                finishFailure(cancelled);
                return;
            }
            acquired.put(layer, transfer);
            transferNext(index + 1);
        });
    }

    private void finishCancelled() {
        finishFailure(new CancellationException("KV cache transfer batch was cancelled"));
    }

    private void finishFailure(Throwable failure) {
        if (completion.isDone()) return;
        RuntimeException cleanupFailure = closeAcquired();
        if (cleanupFailure != null) failure.addSuppressed(cleanupFailure);
        completion.completeExceptionally(failure);
    }

    private RuntimeException closeAcquired() {
        RuntimeException failure = null;
        var transfers = List.copyOf(acquired.values());
        acquired.clear();
        for (int i = transfers.size() - 1; i >= 0; i--) {
            try {
                transfers.get(i).close();
            } catch (RuntimeException closeFailure) {
                if (failure == null) failure = new RuntimeException(
                        "Failed to release partially completed KV transfers");
                failure.addSuppressed(closeFailure);
            }
        }
        return failure;
    }

    private static Throwable unwrap(Throwable failure) {
        if ((failure instanceof java.util.concurrent.CompletionException
                || failure instanceof java.util.concurrent.ExecutionException)
                && failure.getCause() != null) {
            return failure.getCause();
        }
        return failure;
    }
}
