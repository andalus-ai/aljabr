package tech.kayys.aljabr.cache;

import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Selects the lowest estimated-cost compatible transfer route.
 *
 * <p>Only services that publish a matching capability profile and affirm
 * {@code supports} are candidates. A provider without a profile remains
 * usable through explicit service selection, but cannot participate in
 * cost-based planning.</p>
 */
public final class KVCacheBufferTransferPlanner {
    private KVCacheBufferTransferPlanner() { }

    public static Optional<KVCacheBufferTransferPlan> plan(
            KVCacheBufferReadView source,
            int layer,
            KVCacheBufferTransferTarget target,
            List<? extends KVCacheBufferTransferService> services) {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(target, "target");
        Objects.requireNonNull(services, "services");
        if (layer < 0 || layer >= source.layout().layerCount()) {
            throw new IndexOutOfBoundsException("Layer index out of range: " + layer);
        }

        long bytes = Math.addExact(source.keyRegion(layer).byteLength(),
                source.valueRegion(layer).byteLength());
        KVCacheBufferTransferPlan best = null;
        for (KVCacheBufferTransferService service : services) {
            Objects.requireNonNull(service, "service");
            var profile = service.capabilities(source, layer, target);
            if (profile.isEmpty() || !profile.get().matches(source, layer, target)
                    || !service.supports(source, layer, target)) {
                continue;
            }
            long estimate = profile.get().estimateNanos(bytes);
            if (best == null || estimate < best.estimatedDurationNanos()) {
                best = new KVCacheBufferTransferPlan(service, profile.get(), estimate);
            }
        }
        return Optional.ofNullable(best);
    }
}
