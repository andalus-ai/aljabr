package tech.kayys.aljabr.backend.cpu;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.testkit.TensorViewBackendContract;

class CpuTensorViewBackendContractTest {

    @Test
    void cpuBackendSatisfiesComposedTensorViewContract() {
        try (CpuBackend backend = new CpuBackend()) {
            TensorViewBackendContract.assertTransposeSliceReshapeContract(backend);
        }
    }
}
