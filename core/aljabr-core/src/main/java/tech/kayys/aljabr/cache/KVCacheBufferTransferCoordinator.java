package tech.kayys.aljabr.cache;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;

/**
 * Coordinates explicit per-layer KV buffer transfers without prescribing a
 * backend, memory domain, or execution policy.
 *
 * <p>All layers are preflighted before the first transfer is started. Transfers
 * then run sequentially so providers are not required to support concurrent
 * reads from a borrowed source allocation.</p>
 */
public final class KVCacheBufferTransferCoordinator {
    private KVCacheBufferTransferCoordinator() { }

    /** Transfers every layer in ascending layer order. */
    public static KVCacheBufferTransferOperation transferAll(
            KVCacheBufferReadView source,
            KVCacheBufferTransferService service,
            KVCacheBufferTransferTarget target) {
        Objects.requireNonNull(source, "source");
        List<Integer> layers = new ArrayList<>(source.layout().layerCount());
        for (int layer = 0; layer < source.layout().layerCount(); layer++) {
            layers.add(layer);
        }
        return transfer(source, service, target, layers);
    }

    /**
     * Transfers the requested layers in caller-supplied order.
     *
     * <p>Layer indices must be unique and in range. The service's
     * non-allocating {@code supports} method is checked for every layer before
     * any transfer is started.</p>
     */
    public static KVCacheBufferTransferOperation transfer(
            KVCacheBufferReadView source,
            KVCacheBufferTransferService service,
            KVCacheBufferTransferTarget target,
            List<Integer> requestedLayers) {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(service, "service");
        Objects.requireNonNull(target, "target");
        Objects.requireNonNull(requestedLayers, "requestedLayers");

        List<Integer> layers = List.copyOf(requestedLayers);
        HashSet<Integer> unique = new HashSet<>();
        for (Integer boxedLayer : layers) {
            if (boxedLayer == null) throw new NullPointerException("requested layer");
            int layer = boxedLayer;
            if (layer < 0 || layer >= source.layout().layerCount()) {
                throw new IndexOutOfBoundsException("Layer index out of range: " + layer);
            }
            if (!unique.add(layer)) {
                throw new IllegalArgumentException("Duplicate layer in transfer request: " + layer);
            }
            if (!service.supports(source, layer, target)) {
                throw new IllegalArgumentException(
                        "Transfer service does not support requested layer " + layer);
            }
        }

        KVCacheBufferTransferOperation operation =
                new KVCacheBufferTransferOperation(source, service, target, layers);
        operation.start();
        return operation;
    }
}
