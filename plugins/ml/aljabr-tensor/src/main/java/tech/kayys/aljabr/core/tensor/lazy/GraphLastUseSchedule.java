package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.List;

/**
 * Logical last-use events for a canonical forward execution plan.
 *
 * <p>Events are advisory only: they do not release tensors or storage, and do
 * not establish that a value is safe to overwrite. Constants are borrowed and
 * the graph output is retained for the caller, so neither is included.</p>
 */
public final class GraphLastUseSchedule {
    private GraphLastUseSchedule() {
    }

    /**
     * Groups non-constant, non-output node IDs by their inclusive last-use
     * step. IDs within each step are in ascending order.
     */
    public static List<List<Integer>> from(GraphStructureKey key, GraphExecutionPlan plan) {
        GraphLivenessAnalysis.Result liveness = GraphLivenessAnalysis.analyze(key, plan);
        List<List<Integer>> byStep = new ArrayList<>(liveness.executionStepCount());
        for (int step = 0; step < liveness.executionStepCount(); step++) {
            byStep.add(new ArrayList<>());
        }
        for (GraphLivenessAnalysis.LiveInterval interval : liveness.intervalsByNodeId()) {
            int id = interval.nodeId();
            if (!interval.graphOutput() && key.nodes().get(id).operation() != OpType.CONSTANT) {
                byStep.get(interval.endStep()).add(id);
            }
        }
        return byStep.stream().map(List::copyOf).toList();
    }
}
