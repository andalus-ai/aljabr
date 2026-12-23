package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.backend.TensorOutputStorageContract;
import tech.kayys.aljabr.core.tensor.lazy.OpType;

class CpuOutputStorageContractTest {

    private final CpuBackend backend = new CpuBackend();

    @Test
    void reportsGuaranteedViewsAndConditionalViews() {
        assertContract(OpType.SLICE, TensorOutputStorageContract.Behavior.ALIASES_INPUT);
        assertContract(OpType.TRANSPOSE, TensorOutputStorageContract.Behavior.ALIASES_INPUT);
        assertContract(OpType.RESHAPE, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
        assertContract(OpType.FLATTEN, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
        assertContract(OpType.UNSQUEEZE, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
        assertContract(OpType.SQUEEZE, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
    }

    @Test
    void reportsInputIdentityForNoOpDropoutAndFreshStorageForActiveDropout() {
        TensorOutputStorageContract noOpInference =
                backend.outputStorageContract(OpType.DROPOUT, new Object[] {0.5f, false});
        TensorOutputStorageContract noOpProbability =
                backend.outputStorageContract(OpType.DROPOUT, new Object[] {0.0f, true});
        TensorOutputStorageContract active =
                backend.outputStorageContract(OpType.DROPOUT, new Object[] {0.25f, true});

        assertEquals(TensorOutputStorageContract.Behavior.ALIASES_INPUT, noOpInference.behavior());
        assertEquals(TensorOutputStorageContract.Behavior.ALIASES_INPUT, noOpProbability.behavior());
        assertEquals(TensorOutputStorageContract.Behavior.FRESH_OUTPUT, active.behavior());
    }

    @Test
    void leavesUnverifiedOperationsUnknown() {
        assertEquals(TensorOutputStorageContract.Behavior.UNKNOWN,
                backend.outputStorageContract(OpType.ADD, new Object[0]).behavior());
        assertEquals(TensorOutputStorageContract.Behavior.UNKNOWN,
                backend.outputStorageContract(OpType.DROPOUT, new Object[0]).behavior());
    }

    private void assertContract(OpType operation, TensorOutputStorageContract.Behavior expected) {
        TensorOutputStorageContract contract =
                backend.outputStorageContract(operation, new Object[0]);
        assertEquals(expected, contract.behavior());
        assertEquals(0, contract.inputIndex());
    }
}
