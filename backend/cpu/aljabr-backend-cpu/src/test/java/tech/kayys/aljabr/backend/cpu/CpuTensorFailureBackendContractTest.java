package tech.kayys.aljabr.backend.cpu;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.testkit.TensorFailureBackendContract;

class CpuTensorFailureBackendContractTest {

    @Test
    void cpuBackendRejectsInvalidShapeOperations() {
        try (CpuBackend backend = new CpuBackend()) {
            TensorFailureBackendContract.assertInvalidShapeOperationsRejected(backend);
        }
    }
}
