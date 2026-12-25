package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;

class GraphLastUseScheduleTest {
    @Test
    void schedulesSharedIntermediateOnlyAfterItsFinalConsumer() {
        GraphStructureKey key = new GraphStructureKey(List.of(
                node(0, OpType.ADD, 1, 2),
                node(1, OpType.RELU, 3),
                node(2, OpType.RELU, 3),
                node(3, OpType.RELU, 4),
                node(4, OpType.CONSTANT)), 0);
        List<List<Integer>> schedule = GraphLastUseSchedule.from(key, GraphExecutionPlan.from(key));
        // Execution order: constant 4, shared 3, 1, 2, root 0.
        assertEquals(List.of(List.of(), List.of(), List.of(), List.of(3), List.of(1, 2)), schedule);
        assertThrows(UnsupportedOperationException.class, () -> schedule.add(List.of()));
        assertThrows(UnsupportedOperationException.class, () -> schedule.get(3).add(9));
    }

    @Test
    void excludesRootEvenWhenItIsTheOnlyNode() {
        GraphStructureKey key = new GraphStructureKey(List.of(node(0, OpType.RELU)), 0);
        assertEquals(List.of(List.of()), GraphLastUseSchedule.from(key, GraphExecutionPlan.from(key)));
    }

    @Test
    void rejectsMismatchedPlan() {
        GraphStructureKey key = new GraphStructureKey(List.of(
                node(0, OpType.RELU, 1), node(1, OpType.CONSTANT)), 0);
        assertThrows(IllegalArgumentException.class,
                () -> GraphLastUseSchedule.from(key, new GraphExecutionPlan(List.of(0, 1))));
    }

    private static GraphStructureKey.Node node(int id, OpType op, Integer... inputs) {
        return new GraphStructureKey.Node(id, op, List.of(1L), DType.F32,
                List.of(inputs), List.of());
    }
}
