package tech.kayys.aljabr.gguf.javabackend;

import java.lang.invoke.MethodHandles;
import java.util.logging.Logger;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

class GgufMetalBindingDiscoveryTest {
    @Test
    void explicitDisableSkipsOptionalMetalBindingDiscovery() {
        String previous = System.getProperty("aljabr.metal.disable");
        try {
            System.setProperty("aljabr.metal.disable", "true");

            GgufMetalBindingDiscovery.Result result =
                    GgufMetalBindingDiscovery.discover(Logger.getLogger("test"));

            assertFalse(result.enabled());
            assertNull(result.instance());
            assertNull(result.matrix().q4kHandle());
            assertNull(result.attention().fa4Handle());
            assertNull(result.decode().decodeStepHandle());
        } finally {
            if (previous == null) {
                System.clearProperty("aljabr.metal.disable");
            } else {
                System.setProperty("aljabr.metal.disable", previous);
            }
        }
    }

    @Test
    void partialMatrixBindingKeepsRequiredOperationAndLeavesMissingOptionalOperationsAbsent() throws Throwable {
        PartialMetalBindingFixture fixture = new PartialMetalBindingFixture();

        GgufMetalBindingDiscovery.MatrixOperations operations =
                GgufMetalBindingDiscovery.bindMatrixOperations(
                        PartialMetalBindingFixture.class,
                        fixture,
                        MethodHandles.publicLookup(),
                        Logger.getLogger("test"));

        assertNotNull(operations.q4kHandle());
        assertNull(operations.q4kSoftcapHandle());
        assertNull(operations.q6kHandle());
        assertNull(operations.q6kSoftcapHandle());
        assertNull(operations.q8_0Handle());
        assertNull(operations.pairHandle());
        assertNull(operations.tripleHandle());
        assertNull(operations.batchHandle());
        assertNull(operations.tripleBatchHandle());
    }
    @Test
    void partialFusedBindingKeepsAvailableOperationAndLeavesMissingOptionalOperationsAbsent() throws Throwable {
        PartialMetalBindingFixture fixture = new PartialMetalBindingFixture();

        GgufMetalBindingDiscovery.FusedOperations operations =
                GgufMetalFusedBindings.bindFusedOperations(
                        PartialMetalBindingFixture.class,
                        fixture,
                        MethodHandles.publicLookup(),
                        Logger.getLogger("test"));

        assertNotNull(operations.ffnFusedHandle());
        assertNull(operations.ffnFusedBatchHandle());
        assertNull(operations.woFfnFusedHandle());
        assertNull(operations.woFfnFusedLayerBatchHandle());
        assertNull(operations.woFfnNextQkvFusedHandle());
        assertNull(operations.woFfnLogitsFusedHandle());
        assertNull(operations.softcapHandle());
    }

    @Test
    void partialAttentionBindingKeepsAvailableFlashAttentionOperation() throws Throwable {
        GgufMetalBindingDiscovery.AttentionOperations operations =
                GgufMetalBindingDiscovery.bindAttentionOperations(
                        PartialMetalAttentionBindingFixture.class,
                        MethodHandles.publicLookup(),
                        Logger.getLogger("test"));

        assertNotNull(operations.fa4Handle());
    }

    @Test
    void partialDecodeBindingKeepsAvailableRegistrationOperationAndLeavesMissingOperationsAbsent() throws Throwable {
        PartialMetalDecodeBindingFixture fixture = new PartialMetalDecodeBindingFixture();

        GgufMetalBindingDiscovery.DecodeOperations operations =
                GgufMetalBindingDiscovery.bindDecodeOperations(
                        PartialMetalDecodeBindingFixture.class,
                        fixture,
                        MethodHandles.publicLookup(),
                        Logger.getLogger("test"));

        assertNotNull(operations.registerModelBufferHandle());
        assertNull(operations.initKvCacheHandle());
        assertNull(operations.syncKvCacheHandle());
        assertNull(operations.registerNormBufferHandle());
        assertNull(operations.registerRopeFreqsHandle());
        assertNull(operations.registerDecodeLayerHandle());
        assertNull(operations.registerOutputHandle());
        assertNull(operations.registerTokenEmbdHandle());
        assertNull(operations.decodeStepHandle());
        assertNull(operations.decodeStepTokenHandle());
    }

}
