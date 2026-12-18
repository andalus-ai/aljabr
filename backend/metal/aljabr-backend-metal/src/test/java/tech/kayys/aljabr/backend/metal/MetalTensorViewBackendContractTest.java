package tech.kayys.aljabr.backend.metal;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.testkit.TensorViewBackendContract;

/**
 * Applies the shared logical tensor-view contract to the Metal backend.
 *
 * <p>The operations in this contract currently use Metal's explicit CPU
 * fallback path; this verifies that the public backend preserves logical
 * tensor semantics independently of whether a native Metal device is present.
 * It does not claim native Metal kernel coverage for view operations.</p>
 */
class MetalTensorViewBackendContractTest {

    @Test
    void transposeSliceAndReshapePreserveLogicalValues() {
        try (MetalComputeBackend backend = new MetalComputeBackend()) {
            TensorViewBackendContract.assertTransposeSliceReshapeContract(backend);
        }
    }
}
