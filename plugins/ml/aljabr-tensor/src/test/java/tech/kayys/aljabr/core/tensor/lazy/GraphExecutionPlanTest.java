package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;

class GraphExecutionPlanTest {

    @Test
    void producesDependencyFirstOrderAndVisitsSharedNodesOnce() {
        GraphStructureKey key = key(
                node(0, List.of(1, 2)),
                node(1, List.of(3)),
                node(2, List.of(3)),
                node(3, List.of()));

        GraphExecutionPlan plan = GraphExecutionPlan.from(key);

        assertEquals(List.of(3, 1, 2, 0), plan.topologicalOrder());
    }

    @Test
    void equivalentStructuresProduceEqualPlans() {
        GraphExecutionPlan first = GraphExecutionPlan.from(key(
                node(0, List.of(1, 2)), node(1, List.of(3)),
                node(2, List.of(3)), node(3, List.of())));
        GraphExecutionPlan second = GraphExecutionPlan.from(key(
                node(0, List.of(1, 2)), node(1, List.of(3)),
                node(2, List.of(3)), node(3, List.of())));

        assertEquals(first, second);
    }

    @Test
    void handlesDeepGraphsWithoutRecursion() {
        int depth = 20_000;
        List<GraphStructureKey.Node> nodes = new ArrayList<>(depth + 1);
        for (int id = 0; id <= depth; id++) {
            nodes.add(node(id, id == depth ? List.of() : List.of(id + 1)));
        }

        GraphExecutionPlan plan = GraphExecutionPlan.from(new GraphStructureKey(nodes, 0));

        assertEquals(depth + 1, plan.topologicalOrder().size());
        assertEquals(depth, plan.topologicalOrder().get(0));
        assertEquals(0, plan.topologicalOrder().get(depth));
    }

    @Test
    void planOrderIsDefensivelyImmutable() {
        List<Integer> source = new ArrayList<>(List.of(1, 0));
        GraphExecutionPlan plan = new GraphExecutionPlan(source);
        source.clear();

        assertEquals(List.of(1, 0), plan.topologicalOrder());
        assertThrows(UnsupportedOperationException.class,
                () -> plan.topologicalOrder().add(2));
    }

    @Test
    void rejectsCyclesAndUnknownInputIds() {
        assertThrows(IllegalArgumentException.class, () -> GraphExecutionPlan.from(key(
                node(0, List.of(1)), node(1, List.of(0)))));
        assertThrows(IllegalArgumentException.class, () -> GraphExecutionPlan.from(key(
                node(0, List.of(2)), node(1, List.of()))));
    }

    private static GraphStructureKey key(GraphStructureKey.Node... nodes) {
        return new GraphStructureKey(List.of(nodes), 0);
    }

    private static GraphStructureKey.Node node(int id, List<Integer> inputs) {
        return new GraphStructureKey.Node(id, OpType.ADD, List.of(1L), DType.F32,
                inputs, List.of());
    }
}
