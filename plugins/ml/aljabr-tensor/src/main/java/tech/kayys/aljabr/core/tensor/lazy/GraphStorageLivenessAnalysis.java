package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.List;

/**
 * Logical backing-storage lifetimes for proven alias groups. Intervals are
 * inclusive execution steps, not physical allocation or release instructions.
 * Unresolved values make the analysis incomplete for reuse decisions.
 */
public final class GraphStorageLivenessAnalysis {
    private GraphStorageLivenessAnalysis() {
    }

    public static Result analyze(GraphStructureKey key, GraphExecutionPlan plan,
            GraphValueStorageAnalysis.Result storage) {
        var groups = GraphStorageAliasGroups.analyze(key, plan, storage);
        var values = GraphLivenessAnalysis.analyze(key, plan);
        int count = key.nodes().size();
        int[] ends = new int[count];
        java.util.Arrays.fill(ends, -1);
        List<Integer> unresolved = new ArrayList<>();
        for (int id = 0; id < count; id++) {
            int origin = groups.originFor(id);
            if (origin < 0) {
                unresolved.add(id);
            } else {
                ends[origin] = Math.max(ends[origin], values.intervalFor(id).endStep());
            }
        }
        List<GroupInterval> intervals = new ArrayList<>();
        for (int origin = 0; origin < count; origin++) {
            if (ends[origin] >= 0) {
                var value = values.intervalFor(origin);
                intervals.add(new GroupInterval(origin, value.startStep(), ends[origin],
                        storage.valueFor(origin).storageKind()
                                == GraphValueStorageAnalysis.StorageKind.BORROWED_INPUT));
            }
        }
        return new Result(intervals, unresolved, values.executionStepCount());
    }

    /** Inclusive interval of a proven logical storage origin. */
    public record GroupInterval(int originNodeId, int startStep, int endStep, boolean borrowed) {
        public GroupInterval {
            if (originNodeId < 0 || startStep < 0 || endStep < startStep) {
                throw new IllegalArgumentException("Invalid storage group interval");
            }
        }
    }

    /**
     * Intervals cover only proven groups. Even when complete, borrowed inputs
     * may share physical storage; backend ownership and allocation constraints
     * must be checked separately before any reuse or release.
     */
    public record Result(List<GroupInterval> groups, List<Integer> unresolvedNodeIds,
            int executionStepCount) {
        public Result {
            groups = List.copyOf(groups);
            unresolvedNodeIds = List.copyOf(unresolvedNodeIds);
            if (executionStepCount <= 0) {
                throw new IllegalArgumentException("Invalid execution step count");
            }
        }

        public boolean complete() {
            return unresolvedNodeIds.isEmpty();
        }
    }
}
