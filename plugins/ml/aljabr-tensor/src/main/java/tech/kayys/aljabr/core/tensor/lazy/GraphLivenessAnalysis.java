package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Computes backend-independent logical value lifetimes for an immutable graph plan.
 *
 * <p>Intervals are expressed in execution-step positions from
 * {@link GraphExecutionPlan#topologicalOrder()}. A value starts at the step
 * that produces its node and ends at the step of its final consumer. The root
 * value is kept live through the final plan step because it is the graph result.</p>
 *
 * <p>This is logical graph analysis only. It does not establish tensor ownership,
 * view/alias relationships, allocation sizes, or whether a backend may safely
 * reuse a physical buffer.</p>
 */
public final class GraphLivenessAnalysis {

    private GraphLivenessAnalysis() {
    }

    /**
     * Analyzes a graph key against the deterministic plan compiled from that key.
     *
     * @throws NullPointerException if either argument is null
     * @throws IllegalArgumentException if the plan does not match the graph's
     *         canonical dependency-first order
     */
    public static Result analyze(GraphStructureKey key, GraphExecutionPlan plan) {
        Objects.requireNonNull(key, "key");
        Objects.requireNonNull(plan, "plan");

        GraphExecutionPlan expected = GraphExecutionPlan.from(key);
        if (!expected.equals(plan)) {
            throw new IllegalArgumentException(
                    "Execution plan does not match the graph structure key");
        }

        int nodeCount = key.nodes().size();
        int[] positionByNodeId = new int[nodeCount];
        int[] lastUseByNodeId = new int[nodeCount];
        List<Integer> order = plan.topologicalOrder();

        for (int step = 0; step < order.size(); step++) {
            int nodeId = order.get(step);
            positionByNodeId[nodeId] = step;
            lastUseByNodeId[nodeId] = step;
        }

        for (int step = 0; step < order.size(); step++) {
            int consumerId = order.get(step);
            for (int inputId : key.nodes().get(consumerId).inputIds()) {
                lastUseByNodeId[inputId] = Math.max(lastUseByNodeId[inputId], step);
            }
        }

        int rootId = key.rootId();
        int finalStep = order.size() - 1;
        lastUseByNodeId[rootId] = Math.max(lastUseByNodeId[rootId], finalStep);

        List<LiveInterval> intervals = new ArrayList<>(nodeCount);
        for (int nodeId = 0; nodeId < nodeCount; nodeId++) {
            intervals.add(new LiveInterval(nodeId, positionByNodeId[nodeId],
                    lastUseByNodeId[nodeId], nodeId == rootId));
        }
        return new Result(intervals, rootId, order.size());
    }

    /** Immutable liveness intervals indexed by deterministic graph node ID. */
    public record Result(
            List<LiveInterval> intervalsByNodeId,
            int rootNodeId,
            int executionStepCount) {
        public Result {
            intervalsByNodeId = List.copyOf(intervalsByNodeId);
            if (executionStepCount <= 0
                    || intervalsByNodeId.size() != executionStepCount
                    || rootNodeId < 0
                    || rootNodeId >= intervalsByNodeId.size()) {
                throw new IllegalArgumentException("Invalid graph liveness result dimensions");
            }
            for (int nodeId = 0; nodeId < intervalsByNodeId.size(); nodeId++) {
                LiveInterval interval = intervalsByNodeId.get(nodeId);
                if (interval.nodeId() != nodeId
                        || interval.endStep() >= executionStepCount
                        || interval.graphOutput() != (nodeId == rootNodeId)
                        || (nodeId == rootNodeId
                                && interval.endStep() != executionStepCount - 1)) {
                    throw new IllegalArgumentException("Liveness intervals must be ordered by node ID");
                }
            }
        }

        /**
         * Maximum number of simultaneously live logical node values at any
         * execution step. Intervals are inclusive, so inputs and the value
         * produced by their consumer can all be counted at the same step.
         *
         * <p>This is not a physical buffer count or memory estimate: borrowed
         * inputs, aliases, views and backend allocation policies are not modeled.</p>
         */
        public int peakLiveValueCount() {
            int[] changes = new int[executionStepCount];
            for (LiveInterval interval : intervalsByNodeId) {
                changes[interval.startStep()]++;
                if (interval.endStep() < executionStepCount - 1) {
                    changes[interval.endStep() + 1]--;
                }
            }
            int live = 0;
            int peak = 0;
            for (int change : changes) {
                live += change;
                peak = Math.max(peak, live);
            }
            return peak;
        }

        public LiveInterval intervalFor(int nodeId) {
            return intervalsByNodeId.get(nodeId);
        }
    }

    /** Inclusive logical lifetime of one node's produced value. */
    public record LiveInterval(
            int nodeId,
            int startStep,
            int endStep,
            boolean graphOutput) {
        public LiveInterval {
            if (nodeId < 0 || startStep < 0 || endStep < startStep) {
                throw new IllegalArgumentException("Invalid logical value live interval");
            }
        }
    }
}
