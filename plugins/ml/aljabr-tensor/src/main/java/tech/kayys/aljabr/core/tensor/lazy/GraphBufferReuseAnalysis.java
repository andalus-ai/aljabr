package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Assesses whether two logical graph values are candidates to share a future
 * physical buffer slot.
 *
 * <p>Non-overlapping lifetimes are necessary, but not sufficient, for reuse.
 * Both values must also be executor-managed and have operation contracts
 * proving independently owned storage. At present, CONTIGUOUS provides that
 * guarantee; RESHAPE is explicitly marked as potentially aliasing, and other
 * computed operations remain unknown. Only proven-fresh outputs can pass
 * this gate.</p>
 *
 * <p>This class is diagnostic only. It does not allocate, assign, or reuse
 * buffers and has no backend dependency.</p>
 */
public final class GraphBufferReuseAnalysis {

    private GraphBufferReuseAnalysis() {
    }

    public static Result analyze(
            GraphStructureKey key,
            GraphExecutionPlan plan,
            GraphLivenessAnalysis.Result liveness,
            GraphValueStorageAnalysis.Result storage) {
        Objects.requireNonNull(key, "key");
        Objects.requireNonNull(plan, "plan");
        Objects.requireNonNull(liveness, "liveness");
        Objects.requireNonNull(storage, "storage");

        if (!GraphExecutionPlan.from(key).equals(plan)
                || liveness.executionStepCount() != key.nodes().size()
                || liveness.rootNodeId() != key.rootId()
                || storage.valuesByNodeId().size() != key.nodes().size()) {
            throw new IllegalArgumentException("Reuse analysis inputs do not describe the same graph");
        }

        List<Value> values = new ArrayList<>(key.nodes().size());
        for (int nodeId = 0; nodeId < key.nodes().size(); nodeId++) {
            GraphValueStorageAnalysis.ValueStorage valueStorage = storage.valueFor(nodeId);
            values.add(new Value(nodeId, valueStorage.storageKind(),
                    valueStorage.aliasKnowledge(), liveness.intervalFor(nodeId)));
        }
        return new Result(values);
    }

    public enum Decision {
        ELIGIBLE,
        BLOCKED_SAME_VALUE,
        BLOCKED_BORROWED_INPUT,
        BLOCKED_OVERLAPPING_LIFETIMES,
        BLOCKED_POTENTIAL_ALIASING,
        BLOCKED_ALIASING,
        BLOCKED_UNKNOWN_ALIASING
    }

    public record Value(
            int nodeId,
            GraphValueStorageAnalysis.StorageKind storageKind,
            GraphValueStorageAnalysis.AliasKnowledge aliasKnowledge,
            GraphLivenessAnalysis.LiveInterval liveInterval) {
        public Value {
            if (nodeId < 0) {
                throw new IllegalArgumentException("nodeId must be non-negative");
            }
            Objects.requireNonNull(storageKind, "storageKind");
            Objects.requireNonNull(aliasKnowledge, "aliasKnowledge");
            Objects.requireNonNull(liveInterval, "liveInterval");
            if (liveInterval.nodeId() != nodeId) {
                throw new IllegalArgumentException("Reuse value and lifetime node IDs must match");
            }
        }
    }

    public record Assessment(int firstNodeId, int secondNodeId, Decision decision) {
        public Assessment {
            if (firstNodeId < 0 || secondNodeId < 0 || firstNodeId >= secondNodeId) {
                throw new IllegalArgumentException("Reuse pairs must use distinct ascending node IDs");
            }
            Objects.requireNonNull(decision, "decision");
        }

        public boolean eligible() {
            return decision == Decision.ELIGIBLE;
        }
    }

    public record Result(List<Value> valuesByNodeId) {
        public Result {
            valuesByNodeId = List.copyOf(Objects.requireNonNull(valuesByNodeId, "valuesByNodeId"));
            if (valuesByNodeId.isEmpty()) {
                throw new IllegalArgumentException("Reuse analysis requires at least one graph value");
            }
            for (int nodeId = 0; nodeId < valuesByNodeId.size(); nodeId++) {
                if (valuesByNodeId.get(nodeId).nodeId() != nodeId) {
                    throw new IllegalArgumentException("Reuse values must be ordered by node ID");
                }
            }
        }

        /** Assess a pair in O(1); no quadratic candidate list is materialized. */
        public Assessment assess(int firstNodeId, int secondNodeId) {
            if (firstNodeId < 0 || firstNodeId >= valuesByNodeId.size()
                    || secondNodeId < 0 || secondNodeId >= valuesByNodeId.size()) {
                throw new IndexOutOfBoundsException("Unknown graph node in reuse assessment");
            }
            if (firstNodeId == secondNodeId) {
                throw new IllegalArgumentException("A value cannot reuse its own buffer slot");
            }
            int first = Math.min(firstNodeId, secondNodeId);
            int second = Math.max(firstNodeId, secondNodeId);
            Value left = valuesByNodeId.get(first);
            Value right = valuesByNodeId.get(second);

            Decision decision;
            if (left.storageKind() != GraphValueStorageAnalysis.StorageKind.EXECUTOR_MANAGED_OUTPUT
                    || right.storageKind() != GraphValueStorageAnalysis.StorageKind.EXECUTOR_MANAGED_OUTPUT) {
                decision = Decision.BLOCKED_BORROWED_INPUT;
            } else if (overlaps(left.liveInterval(), right.liveInterval())) {
                decision = Decision.BLOCKED_OVERLAPPING_LIFETIMES;
            } else if (left.aliasKnowledge() == GraphValueStorageAnalysis.AliasKnowledge.MAY_ALIAS_INPUT
                    || right.aliasKnowledge() == GraphValueStorageAnalysis.AliasKnowledge.MAY_ALIAS_INPUT) {
                decision = Decision.BLOCKED_POTENTIAL_ALIASING;
            } else if (left.aliasKnowledge() != GraphValueStorageAnalysis.AliasKnowledge.FRESH_STORAGE
                    || right.aliasKnowledge() != GraphValueStorageAnalysis.AliasKnowledge.FRESH_STORAGE) {
                decision = Decision.BLOCKED_UNKNOWN_ALIASING;
            } else if (left.aliasKnowledge() != GraphValueStorageAnalysis.AliasKnowledge.UNIQUE_STORAGE
                    || right.aliasKnowledge() != GraphValueStorageAnalysis.AliasKnowledge.UNIQUE_STORAGE) {
                decision = Decision.BLOCKED_ALIASING;
            } else {
                decision = Decision.ELIGIBLE;
            }
            return new Assessment(first, second, decision);
        }

        private static boolean overlaps(
                GraphLivenessAnalysis.LiveInterval first,
                GraphLivenessAnalysis.LiveInterval second) {
            return first.startStep() <= second.endStep()
                    && second.startStep() <= first.endStep();
        }

        /** Count outputs whose storage is not proven fresh and independent. */
        public long outputsWithoutFreshStorageGuarantee() {
            return valuesByNodeId.stream()
                    .filter(value -> value.storageKind()
                            == GraphValueStorageAnalysis.StorageKind.EXECUTOR_MANAGED_OUTPUT)
                    .filter(value -> value.aliasKnowledge()
                            != GraphValueStorageAnalysis.AliasKnowledge.FRESH_STORAGE)
                    .count();
        }

        /** Count outputs for which no operation-level alias relationship is known. */
        public long outputsWithUnknownAliasing() {
            return valuesByNodeId.stream()
                    .filter(value -> value.storageKind()
                            == GraphValueStorageAnalysis.StorageKind.EXECUTOR_MANAGED_OUTPUT)
                    .filter(value -> value.aliasKnowledge()
                            == GraphValueStorageAnalysis.AliasKnowledge.UNKNOWN)
                    .count();
        }
    }
}
