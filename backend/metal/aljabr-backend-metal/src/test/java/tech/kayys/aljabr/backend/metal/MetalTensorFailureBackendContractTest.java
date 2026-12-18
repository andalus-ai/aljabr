package tech.kayys.aljabr.backend.metal;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.testkit.TensorFailureBackendContract;

/**
 * Applies shared invalid-input semantics to Metal, including its CPU fallback
 * path when an operation is delegated.
 */
class MetalTensorFailureBackendContractTest {

    @Test
    void metalBackendRejectsInvalidShapeOperations() {
        try (MetalComputeBackend backend = new MetalComputeBackend()) {
            TensorFailureBackendContract.assertInvalidShapeOperationsRejected(backend);
        }
    }
}
