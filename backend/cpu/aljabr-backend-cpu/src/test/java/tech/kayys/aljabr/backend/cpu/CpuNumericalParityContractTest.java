package tech.kayys.aljabr.backend.cpu;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.testkit.NumericalParityBackendContract;

class CpuNumericalParityContractTest {

    @Test
    void coreOperatorsMatchDoubleScalarReference() {
        try (CpuBackend backend = new CpuBackend()) {
            NumericalParityBackendContract.assertCoreOperatorsMatchScalarDoubleReference(
                    backend,
                    1.0e-4f,
                    1.0e-5f,
                    1.0e-4f,
                    1.0e-5f);
        }
    }
}
