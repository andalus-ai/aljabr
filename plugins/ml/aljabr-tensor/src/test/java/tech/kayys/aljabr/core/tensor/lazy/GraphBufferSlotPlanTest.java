package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.*;

import java.lang.reflect.Proxy;
import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.backend.TensorOutputStorageContract;
import tech.kayys.aljabr.core.tensor.DType;

class GraphBufferSlotPlanTest {
    private static ComputeBackend backend(boolean alias) {
        return (ComputeBackend) Proxy.newProxyInstance(
                ComputeBackend.class.getClassLoader(), new Class<?>[] { ComputeBackend.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("outputStorageContract")) {
                        return alias && args[0] == OpType.SILU
                                ? TensorOutputStorageContract.mayAliasInput(0)
                                : TensorOutputStorageContract.freshOutput();
                    }
                    throw new UnsupportedOperationException(method.getName());
                });
    }

    private static GraphStructureKey graph() {
        return new GraphStructureKey(List.of(
                node(0, OpType.ADD, List.of(2, 4)),
                node(1, OpType.RELU, List.of(3)),
                node(2, OpType.SILU, List.of(1)),
                node(3, OpType.CONSTANT, List.of()),
                node(4, OpType.SIGMOID, List.of(5)),
                node(5, OpType.CONSTANT, List.of())), 0);
    }

    private static GraphStructureKey.Node node(int id, OpType op, List<Integer> inputs) {
        return new GraphStructureKey.Node(id, op, List.of(4L), DType.F32, inputs, List.of());
    }

    @Test
    void sharesOnlyAcrossDisjointLifetimesAndNeverAssignsBorrowedInputs() {
        GraphBufferSlotPlan.Result result = GraphBufferSlotPlan.analyze(graph(), backend(false));
        assertTrue(result.sharingAllowed());
        assertEquals(-1, result.slotFor(3));
        assertEquals(-1, result.slotFor(5));
        assertEquals(result.slotFor(1), result.slotFor(4));
        assertNotEquals(result.slotFor(1), result.slotFor(2));
        assertNotEquals(result.slotFor(2), result.slotFor(4));
        assertTrue(result.reusedValueCount() > 0);
        assertThrows(UnsupportedOperationException.class, () -> result.slots().clear());
    }

    @Test
    void possibleAliasDisablesSharingForEntireGraph() {
        GraphBufferSlotPlan.Result result = GraphBufferSlotPlan.analyze(graph(), backend(true));
        assertFalse(result.sharingAllowed());
        assertEquals(-1, result.slotFor(2));
        assertEquals(0, result.reusedValueCount());
        assertNotEquals(result.slotFor(1), result.slotFor(4));
    }

    @Test
    void rejectsMissingBackend() {
        assertThrows(NullPointerException.class, () -> GraphBufferSlotPlan.analyze(graph(), null));
    }
}
