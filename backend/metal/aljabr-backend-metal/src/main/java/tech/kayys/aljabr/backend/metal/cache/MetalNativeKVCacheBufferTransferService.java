package tech.kayys.aljabr.backend.metal.cache;

import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.CompletionStage;

import tech.kayys.aljabr.cache.KVCacheBufferLayout;
import tech.kayys.aljabr.cache.KVCacheBufferReadView;
import tech.kayys.aljabr.cache.KVCacheBufferRegion;
import tech.kayys.aljabr.cache.KVCacheBufferTransfer;
import tech.kayys.aljabr.cache.KVCacheBufferTransferCapabilities;
import tech.kayys.aljabr.cache.KVCacheBufferTransferKind;
import tech.kayys.aljabr.cache.KVCacheBufferTransferMetadata;
import tech.kayys.aljabr.cache.KVCacheBufferTransferService;
import tech.kayys.aljabr.cache.KVCacheBufferTransferTarget;
import tech.kayys.aljabr.cache.KVCacheElementType;
import tech.kayys.aljabr.cache.KVCacheLayout;
import tech.kayys.aljabr.cache.KVCacheMemoryDomain;
import tech.kayys.aljabr.cache.NativeKVCacheBufferAccess;
import tech.kayys.aljabr.metal.binding.MetalBinding;

/**
 * Explicit transfer adapter from CPU FFM-native FLOAT32 KV storage to Metal
 * shared-storage buffers on the selected device.
 *
 * <p>This adapter performs a real host-to-device allocation and copy. It is
 * intentionally separate from Metal's direct-borrowing consumer.</p>
 */
public final class MetalNativeKVCacheBufferTransferService
        implements KVCacheBufferTransferService {

    private final MetalBinding binding;
    private final MetalKVCacheTransferCostProfile costProfile;

    public MetalNativeKVCacheBufferTransferService() {
        this(MetalBinding.getInstance());
    }

    public MetalNativeKVCacheBufferTransferService(MetalBinding binding) {
        this(binding, unknownProfile(binding));
    }

    /**
     * Creates an adapter with an optional hardware-calibrated cost profile.
     * A profile for another device is ignored; route support is unchanged.
     */
    public MetalNativeKVCacheBufferTransferService(
            MetalBinding binding, MetalKVCacheTransferCostProfile costProfile) {
        this.binding = Objects.requireNonNull(binding, "binding");
        this.costProfile = Objects.requireNonNull(costProfile, "costProfile");
    }

    private static MetalKVCacheTransferCostProfile unknownProfile(MetalBinding binding) {
        Objects.requireNonNull(binding, "binding");
        String deviceId = binding.deviceName();
        return MetalKVCacheTransferCostProfile.unknown(
                deviceId == null || deviceId.isBlank() ? "uninitialized" : deviceId);
    }

    @Override
    public boolean supports(KVCacheBufferReadView source, int layer,
            KVCacheBufferTransferTarget target) {
        if (source == null || target == null || !binding.isRuntimeActive()
                || !binding.supportsKVBufferAllocation()) {
            return false;
        }
        if (!"metal".equals(target.backendId())
                || target.memoryDomain() != KVCacheMemoryDomain.DEVICE
                || !binding.deviceName().equals(target.deviceId())
                || target.elementType() != KVCacheElementType.FLOAT32) {
            return false;
        }
        if (layer < 0 || layer >= source.layout().layerCount()
                || !"cpu".equals(source.backendId())) {
            return false;
        }

        KVCacheBufferRegion key = source.keyRegion(layer);
        KVCacheBufferRegion value = source.valueRegion(layer);
        if (!isSupportedSourceRegion(key) || !isSupportedSourceRegion(value)) {
            return false;
        }

        KVCacheBufferLayout expected = KVCacheBufferLayout.sequenceMajor(
                source.visibleSequenceLength(),
                source.layout().kvHeads(layer),
                source.layout().headDimension(layer));
        if (!expected.equals(source.keyLayout(layer))
                || !expected.equals(source.valueLayout(layer))) {
            return false;
        }
        long requiredBytes = expected.minimumByteLength(Float.BYTES);
        return key.byteLength() == requiredBytes && value.byteLength() == requiredBytes;
    }

    @Override
    public Optional<KVCacheBufferTransferCapabilities> capabilities(
            KVCacheBufferReadView source, int layer,
            KVCacheBufferTransferTarget target) {
        if (!supports(source, layer, target)) {
            return Optional.empty();
        }
        KVCacheBufferRegion key = source.keyRegion(layer);
        KVCacheBufferRegion value = source.valueRegion(layer);
        if (key.memoryDomain() != KVCacheMemoryDomain.HOST_NATIVE
                || value.memoryDomain() != KVCacheMemoryDomain.HOST_NATIVE) {
            return Optional.empty();
        }

        // Throughput and setup latency are intentionally unknown until measured
        // on the selected Metal device; zero means "not estimated" to the planner.
        return Optional.of(new KVCacheBufferTransferCapabilities(
                source.backendId(), KVCacheMemoryDomain.HOST_NATIVE,
                target.backendId(), target.memoryDomain(), target.deviceId(),
                KVCacheElementType.FLOAT32,
                Float.BYTES, Float.BYTES,
                1,
                costProfile.appliesTo(target.deviceId())
                        ? costProfile.estimatedSetupNanos() : 0L,
                costProfile.appliesTo(target.deviceId())
                        ? costProfile.estimatedBytesPerSecond() : 0L));
    }

    @Override
    public CompletionStage<KVCacheBufferTransfer> transfer(
            KVCacheBufferReadView source, int layer, KVCacheBufferTransferTarget target) {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(target, "target");
        if (!supports(source, layer, target)) {
            throw new IllegalArgumentException(
                    "Source KV regions or destination are not supported by the Metal native transfer adapter");
        }

        // Do not read a provider allocation until its writes are visible.
        return source.readiness().thenApply(ignored -> copyLayer(source, layer, target));
    }

    private KVCacheBufferTransfer copyLayer(
            KVCacheBufferReadView source, int layer, KVCacheBufferTransferTarget target) {
        KVCacheBufferRegion key = source.keyRegion(layer);
        KVCacheBufferRegion value = source.valueRegion(layer);
        KVCacheLayout destinationLayout = source.layout();
        MetalKVCacheStorage destination = new MetalKVCacheStorage(destinationLayout, binding);
        boolean success = false;
        try {
            NativeKVCacheBufferAccess.withReadOnlySegment(source, key, segment -> {
                destination.copyFromHostRegion(layer, true, segment, 0, key.byteLength());
                return null;
            });
            NativeKVCacheBufferAccess.withReadOnlySegment(source, value, segment -> {
                destination.copyFromHostRegion(layer, false, segment, 0, value.byteLength());
                return null;
            });

            long bytes = Math.addExact(key.byteLength(), value.byteLength());
            KVCacheBufferTransferMetadata metadata = new KVCacheBufferTransferMetadata(
                    KVCacheBufferTransferKind.HOST_DEVICE_COPY,
                    bytes, source.backendId(), target.backendId());
            KVCacheBufferReadView destinationView =
                    destination.openBufferReadView(source.visibleSequenceLength());
            success = true;
            return new OwnedMetalTransfer(destination, destinationView, metadata);
        } finally {
            if (!success) {
                destination.close();
            }
        }
    }

    private static boolean isSupportedSourceRegion(KVCacheBufferRegion region) {
        return NativeKVCacheBufferAccess.supports(region);
    }

    private static final class OwnedMetalTransfer implements KVCacheBufferTransfer {
        private final MetalKVCacheStorage storage;
        private final KVCacheBufferReadView destinationView;
        private final KVCacheBufferTransferMetadata metadata;
        private boolean closed;

        private OwnedMetalTransfer(MetalKVCacheStorage storage,
                KVCacheBufferReadView destinationView,
                KVCacheBufferTransferMetadata metadata) {
            this.storage = storage;
            this.destinationView = destinationView;
            this.metadata = metadata;
        }

        @Override
        public synchronized KVCacheBufferReadView destinationView() {
            if (closed) {
                throw new IllegalStateException("KV buffer transfer is closed");
            }
            return destinationView;
        }

        @Override
        public KVCacheBufferTransferMetadata metadata() {
            return metadata;
        }

        @Override
        public synchronized void close() {
            if (closed) return;
            closed = true;
            try {
                destinationView.close();
            } finally {
                storage.close();
            }
        }
    }
}
