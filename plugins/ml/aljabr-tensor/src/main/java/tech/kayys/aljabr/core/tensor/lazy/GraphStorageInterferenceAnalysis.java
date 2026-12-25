package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Classifies lifetime interference between proven logical storage groups.
 * This is a conservative planning fact only; it does not allocate or reuse memory.
 */
public final class GraphStorageInterferenceAnalysis {
    private GraphStorageInterferenceAnalysis() {
    }

    public static Result analyze(GraphStorageLivenessAnalysis.Result liveness) {
        Objects.requireNonNull(liveness, "liveness");
        List<Pair> pairs = new ArrayList<>();
        List<GraphStorageLivenessAnalysis.GroupInterval> groups = liveness.groups();
        for (int left = 0; left < groups.size(); left++) {
            for (int right = left + 1; right < groups.size(); right++) {
                var a = groups.get(left);
                var b = groups.get(right);
                boolean overlaps = a.startStep() <= b.endStep() && b.startStep() <= a.endStep();
                Relation relation;
                if (overlaps) {
                    relation = Relation.INTERFERES;
                } else if (!liveness.complete() || a.borrowed() || b.borrowed()) {
                    relation = Relation.UNKNOWN;
                } else {
                    relation = Relation.DISJOINT;
                }
                pairs.add(new Pair(a.originNodeId(), b.originNodeId(), relation));
            }
        }
        return new Result(pairs, liveness.complete());
    }

    public enum Relation {
        /** Inclusive logical lifetimes overlap. */
        INTERFERES,
        /** Lifetimes are disjoint and the analysis is complete for both owned groups. */
        DISJOINT,
        /** Unresolved aliasing or borrowed ownership prevents a safe conclusion. */
        UNKNOWN
    }

    public record Pair(int firstOriginNodeId, int secondOriginNodeId, Relation relation) {
        public Pair {
            if (firstOriginNodeId < 0 || secondOriginNodeId <= firstOriginNodeId) {
                throw new IllegalArgumentException("Storage pair must use ascending distinct origin IDs");
            }
            Objects.requireNonNull(relation, "relation");
        }
    }

    public record Result(List<Pair> pairs, boolean complete) {
        public Result {
            pairs = List.copyOf(pairs);
        }

        public Relation relationBetween(int firstOriginNodeId, int secondOriginNodeId) {
            if (firstOriginNodeId == secondOriginNodeId) {
                return Relation.INTERFERES;
            }
            int first = Math.min(firstOriginNodeId, secondOriginNodeId);
            int second = Math.max(firstOriginNodeId, secondOriginNodeId);
            return pairs.stream()
                    .filter(pair -> pair.firstOriginNodeId() == first
                            && pair.secondOriginNodeId() == second)
                    .map(Pair::relation)
                    .findFirst()
                    .orElseThrow(() -> new IllegalArgumentException("Unknown storage origin pair"));
        }

        /** True only when non-overlap is proven and no unresolved aliases remain. */
        public boolean canShareAllocation(int firstOriginNodeId, int secondOriginNodeId) {
            return relationBetween(firstOriginNodeId, secondOriginNodeId) == Relation.DISJOINT;
        }
    }
}
