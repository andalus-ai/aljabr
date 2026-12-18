package tech.kayys.aljabr.backend.hat;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.testkit.TensorFailureBackendContract;

/** Verifies invalid tensor inputs are rejected by HAT and its CPU delegates. */
class HatTensorFailureBackendContractTest {

    @Test
    void hatBackendRejectsInvalidShapeOperations() {
        try (HatComputeBackend backend = new HatComputeBackend()) {
            TensorFailureBackendContract.assertInvalidShapeOperationsRejected(backend);
        }
    }
}
