package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Groups values proven to share backing storage by backend contracts.
 * Group IDs identify logical storage origins, not physical addresses. Distinct
 * borrowed inputs may themselves alias at runtime; unresolved values must not
 * be treated as independent allocations.
 */
public final class GraphStorageAliasGroups {
    private GraphStorageAliasGroups() {
    }

    public static Result analyze(GraphStructureKey key, GraphExecutionPlan plan,
            GraphValueStorageAnalysis.Result storage) {
        Objects.requireNonNull(key, "key");
        Objects.requireNonNull(plan, "plan");
        Objects.requireNonNull(storage, "storage");
        if (!GraphExecutionPlan.from(key).equals(plan)
                || storage.valuesByNodeId().size() != key.nodes().size()) {
            throw new IllegalArgumentException("Storage analysis and plan must match graph dimensions");
        }
        int[] origins = new int[key.nodes().size()];
        java.util.Arrays.fill(origins, -1);
        for (int id : plan.topologicalOrder()) {
            GraphValueStorageAnalysis.ValueStorage value = storage.valueFor(id);
            GraphStructureKey.Node node = key.nodes().get(id);
            if ((node.operation() == OpType.CONSTANT)
                    != (value.storageKind() == GraphValueStorageAnalysis.StorageKind.BORROWED_INPUT)) {
                throw new IllegalArgumentException("Storage kind does not match graph node " + id);
            }
            origins[id] = switch (value.aliasKnowledge()) {
                case NOT_APPLICABLE, FRESH_STORAGE -> id;
                case ALIASES_INPUT -> {
                    int input = value.aliasInputNodeId();
                    if (!node.inputIds().contains(input)) {
                        throw new IllegalArgumentException("Alias must reference an input of node " + id);
                    }
                    yield origins[input];
                }
                case MAY_ALIAS_INPUT, UNKNOWN -> -1;
            };
            if (value.aliasKnowledge() == GraphValueStorageAnalysis.AliasKnowledge.MAY_ALIAS_INPUT
                    && !node.inputIds().contains(value.aliasInputNodeId())) {
                throw new IllegalArgumentException("Possible alias must reference an input of node " + id);
            }
        }
        List<Integer> result = new ArrayList<>(origins.length);
        for (int origin : origins) {
            result.add(origin);
        }
        return new Result(result);
    }

    /**
     * Origin node IDs indexed by value node ID; -1 means unresolved.
     * An exact alias of an unresolved value remains unresolved.
     */
    public record Result(List<Integer> originsByNodeId) {
        public Result {
            originsByNodeId = List.copyOf(originsByNodeId);
        }

        public int originFor(int nodeId) {
            return originsByNodeId.get(nodeId);
        }

        public boolean isResolved(int nodeId) {
            return originFor(nodeId) >= 0;
        }
    }
}
