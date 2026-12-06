package tech.kayys.aljabr.backend.cpu;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.testkit.AxisMaxBackendContract;

class CpuAxisMaxBackendContractTest {

    @Test
    void cpuBackendSatisfiesSharedAxisMaximumContract() {
        try (CpuBackend backend = new CpuBackend()) {
            AxisMaxBackendContract.assertAxisMaxContract(
                    backend, AxisMaxBackendContract.ResultOwnership.SELECTED_BACKEND);
        }
    }
}
