package tech.kayys.aljabr.backend.hat;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.testkit.TensorFailureBackendContract;

/**
 * Applies shared invalid-input semantics to HAT operations that delegate
 * validation and execution to the CPU fallback.
 */
class HatTensorFailureBackendContractTest {

    @Test
    void hatBackendRejectsInvalidShapeOperations() {
        try (HatComputeBackend backend = new HatComputeBackend()) {
            TensorFailureBackendContract.assertInvalidShapeOperationsRejected(backend);
        }
    }
}
