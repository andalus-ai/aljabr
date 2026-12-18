package tech.kayys.aljabr.backend.metal;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.testkit.TensorFailureBackendContract;

/**
 * Verifies invalid view inputs are rejected through Metal's CPU-delegated
 * reshape and slice operations. Native matmul is intentionally not invoked
 * with invalid dimensions by this test.
 */
class MetalTensorFailureBackendContractTest {

    @Test
    void metalBackendRejectsInvalidViewOperations() {
        try (MetalComputeBackend backend = new MetalComputeBackend()) {
            TensorFailureBackendContract.assertInvalidViewOperationsRejected(backend);
        }
    }
}
