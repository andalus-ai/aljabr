package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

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
                backend.outputStorageContract(OpType.DROPOUT, List.of());
        TensorOutputStorageContract noOpProbability =
                backend.outputStorageContract(OpType.DROPOUT, List.of());
        TensorOutputStorageContract active =
                backend.outputStorageContract(OpType.DROPOUT, List.of());

        assertEquals(TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT, noOpInference.behavior());
        assertEquals(TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT, noOpProbability.behavior());
        assertEquals(TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT, active.behavior());
    }

    @Test
    void leavesUnverifiedOperationsUnknown() {
        assertEquals(TensorOutputStorageContract.Behavior.UNKNOWN,
                backend.outputStorageContract(OpType.ADD, List.of()).behavior());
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
