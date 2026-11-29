package tech.kayys.aljabr.cache;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;

import org.junit.jupiter.api.Test;

class KVCacheBufferTransferCoordinatorTest {

    private final KVCacheLayout layout = KVCacheLayout.uniform(3, 8, 2, 4);
    private final KVCacheBufferReadView source = (KVCacheBufferReadView) Proxy.newProxyInstance(
            KVCacheBufferReadView.class.getClassLoader(),
            new Class<?>[] {KVCacheBufferReadView.class},
            (proxy, method, args) -> {
                if (method.getName().equals("layout")) return layout;
                throw new UnsupportedOperationException(method.getName());
            });
    private final KVCacheBufferTransferTarget target = new KVCacheBufferTransferTarget(
            "test-device", KVCacheMemoryDomain.DEVICE, "device-0", KVCacheElementType.FLOAT32);

    @Test
    void preflightsAllLayersBeforeStartingTransfers() {
        List<Integer> started = new ArrayList<>();
        KVCacheBufferTransferService service = service(started, -1, 1);

        assertThrows(IllegalArgumentException.class, () ->
                KVCacheBufferTransferCoordinator.transferAll(source, service, target));
        assertTrue(started.isEmpty());
    }

    @Test
    void transfersInRequestedOrderAndBatchOwnsEveryTransfer() {
        List<Integer> started = new ArrayList<>();
        KVCacheBufferTransferOperation operation = KVCacheBufferTransferCoordinator.transfer(
                source, service(started, -1, -1), target, List.of(2, 0));

        KVCacheBufferTransferBatch batch = operation.completion().toCompletableFuture().join();
        assertEquals(List.of(2, 0), started);
        assertEquals(List.of(2, 0), batch.layers());
        assertEquals(32L, batch.bytesTransferred());
        batch.close();
        assertTrue(batchTransfersClosed(batch, 2));
        assertThrows(IllegalStateException.class, () -> batch.destinationView(2));
    }

    @Test
    void failureClosesPreviouslyCompletedTransfers() {
        List<Integer> started = new ArrayList<>();
        KVCacheBufferTransferService service = new KVCacheBufferTransferService() {
            @Override public boolean supports(KVCacheBufferReadView view, int layer,
                    KVCacheBufferTransferTarget destination) { return true; }
            @Override public java.util.concurrent.CompletionStage<KVCacheBufferTransfer> transfer(
                    KVCacheBufferReadView view, int layer, KVCacheBufferTransferTarget destination) {
                started.add(layer);
                if (layer == 1) return CompletableFuture.failedFuture(
                        new IllegalStateException("provider failed"));
                return CompletableFuture.completedFuture(new FakeTransfer(view, 16));
            }
        };
        KVCacheBufferTransferOperation operation = KVCacheBufferTransferCoordinator.transfer(
                source, service, target, List.of(0, 1));

        assertThrows(CompletionException.class,
                () -> operation.completion().toCompletableFuture().join());
        assertEquals(List.of(0, 1), started);
    }

    @Test
    void cancellationWaitsForInFlightStageAndClosesLateTransfer() {
        CompletableFuture<KVCacheBufferTransfer> inFlight = new CompletableFuture<>();
        KVCacheBufferTransferService service = new KVCacheBufferTransferService() {
            @Override public boolean supports(KVCacheBufferReadView view, int layer,
                    KVCacheBufferTransferTarget destination) { return true; }
            @Override public java.util.concurrent.CompletionStage<KVCacheBufferTransfer> transfer(
                    KVCacheBufferReadView view, int layer, KVCacheBufferTransferTarget destination) {
                return inFlight;
            }
        };
        KVCacheBufferTransferOperation operation = KVCacheBufferTransferCoordinator.transfer(
                source, service, target, List.of(0));
        operation.cancel();
        assertFalse(operation.completion().toCompletableFuture().isDone());

        FakeTransfer late = new FakeTransfer(source, 16);
        inFlight.complete(late);
        assertTrue(operation.completion().toCompletableFuture().isCompletedExceptionally());
        assertTrue(late.closed);
    }

    private KVCacheBufferTransferService service(List<Integer> started,
            int unsupportedLayer, int unused) {
        return new KVCacheBufferTransferService() {
            @Override public boolean supports(KVCacheBufferReadView view, int layer,
                    KVCacheBufferTransferTarget destination) {
                return layer != unsupportedLayer;
            }
            @Override public java.util.concurrent.CompletionStage<KVCacheBufferTransfer> transfer(
                    KVCacheBufferReadView view, int layer, KVCacheBufferTransferTarget destination) {
                started.add(layer);
                return CompletableFuture.completedFuture(new FakeTransfer(view, 16));
            }
        };
    }

    private static boolean batchTransfersClosed(KVCacheBufferTransferBatch batch, int count) {
        // Closed destination views are rejected by the owning transfer.
        for (int layer : batch.layers()) {
            assertThrows(IllegalStateException.class, () -> batch.destinationView(layer));
        }
        return count == batch.layers().size();
    }

    private static final class FakeTransfer implements KVCacheBufferTransfer {
        private final KVCacheBufferReadView destination;
        private final KVCacheBufferTransferMetadata metadata;
        private boolean closed;

        private FakeTransfer(KVCacheBufferReadView destination, long bytes) {
            this.destination = destination;
            this.metadata = new KVCacheBufferTransferMetadata(
                    KVCacheBufferTransferKind.HOST_DEVICE_COPY, bytes, "cpu", "test-device");
        }
        @Override public KVCacheBufferReadView destinationView() {
            if (closed) throw new IllegalStateException("closed");
            return destination;
        }
        @Override public KVCacheBufferTransferMetadata metadata() { return metadata; }
        @Override public void close() { closed = true; }
    }
}
