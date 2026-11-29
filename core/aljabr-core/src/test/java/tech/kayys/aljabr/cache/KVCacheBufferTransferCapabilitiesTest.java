package tech.kayys.aljabr.cache;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.reflect.Proxy;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;

import org.junit.jupiter.api.Test;

class KVCacheBufferTransferCapabilitiesTest {

    private final KVCacheBufferTransferTarget target = new KVCacheBufferTransferTarget(
            "metal", KVCacheMemoryDomain.DEVICE, "metal-0", KVCacheElementType.FLOAT32);

    @Test
    void matchesExactRouteAndElementEncoding() {
        KVCacheBufferReadView source = sourceView();
        KVCacheBufferTransferCapabilities profile = profile(4096, 64, 64);

        assertTrue(profile.matches(source, 0, target));
        KVCacheBufferTransferTarget otherDevice = new KVCacheBufferTransferTarget(
                "metal", KVCacheMemoryDomain.DEVICE, "metal-1", KVCacheElementType.FLOAT32);
        assertFalse(profile.matches(source, 0, otherDevice));
    }

    @Test
    void estimatesSetupAndTransferCostWithoutOverflow() {
        KVCacheBufferTransferCapabilities profile = profile(1024, 64, 64);
        assertEquals(1_000_000_100L, profile.estimateNanos(1024));
        assertEquals(Long.MAX_VALUE, profile.estimateNanos(Long.MAX_VALUE));
    }

    @Test
    void plannerChoosesLowestEstimatedCostAmongSupportedProfiles() {
        KVCacheBufferReadView source = sourceView();
        KVCacheBufferTransferService slower = service(profile(1024, 64, 64));
        KVCacheBufferTransferService faster = service(profile(1024, 64, 128));

        Optional<KVCacheBufferTransferPlan> plan = KVCacheBufferTransferPlanner.plan(
                source, 0, target, List.of(slower, faster));

        assertTrue(plan.isPresent());
        assertEquals(faster, plan.get().service());
        assertEquals(1_000_000_100L, plan.get().estimatedDurationNanos());
    }

    private static KVCacheBufferTransferCapabilities profile(
            long bytesPerSecond, long minAlignment, long preferredAlignment) {
        return new KVCacheBufferTransferCapabilities(
                "cpu", KVCacheMemoryDomain.HOST_NATIVE,
                "metal", KVCacheMemoryDomain.DEVICE, "metal-0",
                KVCacheElementType.FLOAT32, minAlignment, preferredAlignment,
                2, 100, bytesPerSecond);
    }

    private static KVCacheBufferTransferService service(
            KVCacheBufferTransferCapabilities profile) {
        return new KVCacheBufferTransferService() {
            @Override public boolean supports(KVCacheBufferReadView source, int layer,
                    KVCacheBufferTransferTarget destination) {
                return true;
            }
            @Override public Optional<KVCacheBufferTransferCapabilities> capabilities(
                    KVCacheBufferReadView source, int layer,
                    KVCacheBufferTransferTarget destination) {
                return Optional.of(profile);
            }
            @Override public java.util.concurrent.CompletionStage<KVCacheBufferTransfer> transfer(
                    KVCacheBufferReadView source, int layer,
                    KVCacheBufferTransferTarget destination) {
                return CompletableFuture.failedFuture(new UnsupportedOperationException());
            }
        };
    }

    private static KVCacheBufferReadView sourceView() {
        KVCacheLayout layout = KVCacheLayout.uniform(1, 8, 2, 4);
        KVCacheBufferHandle handle = new KVCacheBufferHandle() { };
        KVCacheBufferRegion region = new KVCacheBufferRegion(handle,
                KVCacheMemoryDomain.HOST_NATIVE, "cpu", "",
                KVCacheElementType.FLOAT32, 0, 256);
        return (KVCacheBufferReadView) Proxy.newProxyInstance(
                KVCacheBufferReadView.class.getClassLoader(),
                new Class<?>[] {KVCacheBufferReadView.class},
                (proxy, method, args) -> switch (method.getName()) {
                    case "layout" -> layout;
                    case "keyRegion", "valueRegion" -> region;
                    default -> throw new UnsupportedOperationException(method.getName());
                });
    }
}
