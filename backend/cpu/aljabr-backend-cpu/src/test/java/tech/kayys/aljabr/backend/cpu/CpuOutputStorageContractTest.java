package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.backend.TensorOutputStorageContract;
import tech.kayys.aljabr.core.memory.ArenaTensorAllocator;
import tech.kayys.aljabr.core.tensor.lazy.OpType;

class CpuOutputStorageContractTest {

    private final CpuBackend backend = new CpuBackend();

    @Test
    void reportsVerifiedViewsAndPotentialViews() {
        assertContract(OpType.SLICE, TensorOutputStorageContract.Behavior.ALIASES_INPUT);
        assertContract(OpType.TRANSPOSE, TensorOutputStorageContract.Behavior.ALIASES_INPUT);
        assertContract(OpType.RESHAPE, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
        assertContract(OpType.FLATTEN, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
        assertContract(OpType.UNSQUEEZE, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
        assertContract(OpType.SQUEEZE, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
    }

    @Test
    void keepsDropoutAliasingConservativeUntilItsArgumentContractIsTyped() {
        TensorOutputStorageContract contract =
                backend.outputStorageContract(OpType.DROPOUT, List.of());

        assertEquals(TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT, contract.behavior());
    }

    @Test
    void reportsFreshOutputsOnlyWhenAllocatorGuaranteesConcurrentUniqueness() {
        assertEquals(TensorOutputStorageContract.Behavior.FRESH_OUTPUT,
                backend.outputStorageContract(OpType.ADD, List.of()).behavior());
        assertEquals(TensorOutputStorageContract.Behavior.FRESH_OUTPUT,
                backend.outputStorageContract(OpType.MATMUL, List.of()).behavior());
        assertEquals(TensorOutputStorageContract.Behavior.FRESH_OUTPUT,
                backend.outputStorageContract(OpType.INDEX_SELECT, List.of()).behavior());

        CpuBackend conservativeBackend = new CpuBackend(
                null, CpuBackend.PoolOwnership.BORROWED,
                size -> ArenaTensorAllocator.INSTANCE.allocate(size));
        try {
            assertEquals(TensorOutputStorageContract.Behavior.UNKNOWN,
                    conservativeBackend.outputStorageContract(OpType.ADD, List.of()).behavior());
        } finally {
            conservativeBackend.close();
        }
    }

    @Test
    void keepsConditionalIdentityOperationsAndUnreviewedOperationsConservative() {
        assertContract(OpType.CAST, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
        assertContract(OpType.TO, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
        assertContract(OpType.DROPOUT, TensorOutputStorageContract.Behavior.MAY_ALIAS_INPUT);
        assertEquals(TensorOutputStorageContract.Behavior.UNKNOWN,
                backend.outputStorageContract(OpType.CONTIGUOUS, List.of()).behavior());
        assertEquals(TensorOutputStorageContract.Behavior.UNKNOWN,
                backend.outputStorageContract(OpType.ROPE, List.of()).behavior());
        // Rank-2 flash attention currently allocates outside the configured output allocator.
        assertEquals(TensorOutputStorageContract.Behavior.UNKNOWN,
                backend.outputStorageContract(OpType.ATTENTION, List.of()).behavior());
    }

    private void assertContract(OpType operation, TensorOutputStorageContract.Behavior expected) {
        TensorOutputStorageContract contract =
                backend.outputStorageContract(operation, List.of());
        assertEquals(expected, contract.behavior());
        assertEquals(0, contract.inputIndex());
    }
}
