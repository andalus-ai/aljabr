package tech.kayys.aljabr.backend.hat;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.backend.testkit.TensorViewBackendContract;

/**
 * Verifies logical tensor-view semantics for HAT's explicitly delegated
 * transpose, slice, and reshape operations.
 */
class HatTensorViewBackendContractTest {

    @Test
    void transposeSliceAndReshapePreserveLogicalValuesWithCpuOwnership() {
        try (HatComputeBackend backend = new HatComputeBackend()) {
            TensorViewBackendContract.assertTransposeSliceReshapeContract(
                    backend, CpuBackend.class);
        }
    }
}
