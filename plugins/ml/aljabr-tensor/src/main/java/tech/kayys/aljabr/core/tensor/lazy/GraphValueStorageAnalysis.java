package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Classifies graph values by the ownership responsibility visible to the
 * graph executor, without making backend-specific allocation assumptions.
 *
 * <p>CONSTANT nodes are borrowed from their caller. Non-constant nodes produce
 * materializations managed by the graph lifecycle. Their backing-storage
 * relationship is derived from the conservative operation contract: explicit
 * fresh-materialization guarantees are recognized, view-capable operations
 * are marked as potentially aliasing, and all other operations remain unknown.</p>
 *
 * <p>This analysis is descriptive only. It does not retain, release, allocate,
 * or reuse tensor storage.</p>
 */
public final class GraphValueStorageAnalysis {

    private GraphValueStorageAnalysis() {
    }

    /**
     * Classifies every node in a validated structural graph key.
     *
     * @throws NullPointerException if key is null
     * @throws IllegalArgumentException if the key cannot produce a valid plan
     */
    public static Result analyze(GraphStructureKey key) {
        Objects.requireNonNull(key, "key");
        // Reuse the canonical graph validation (IDs, edges, reachability and cycles).
        GraphExecutionPlan.from(key);

        List<ValueStorage> values = new ArrayList<>(key.nodes().size());
        for (GraphStructureKey.Node node : key.nodes()) {
            if (node.operation() == OpType.CONSTANT) {
                values.add(new ValueStorage(node.id(),
                        StorageKind.BORROWED_INPUT, AliasKnowledge.NOT_APPLICABLE));
            } else {
                values.add(new ValueStorage(node.id(), StorageKind.EXECUTOR_MANAGED_OUTPUT,
                        GraphOperationStorageContract.forOperation(node.operation()).aliasKnowledge()));
            }
        }
        return new Result(values);
    }

    /** Responsibility for the value's tensor handle lifecycle. */
    public enum StorageKind {
        /** Caller-owned leaf; graph execution must not release the input. */
        BORROWED_INPUT,
        /** Operation result tracked and released by the graph materialization lifecycle. */
        EXECUTOR_MANAGED_OUTPUT
    }

    /** What the operation contract establishes about output backing storage. */
    public enum AliasKnowledge {
        /** A borrowed input is not an output alias produced by this graph node. */
        NOT_APPLICABLE,
        /** The operation guarantees independently owned storage, disjoint from its inputs. */
        FRESH_STORAGE,
        /** The operation can return a view or otherwise share storage with an input. */
        MAY_ALIAS_INPUT,
        /** No safe storage relationship is guaranteed by the current contract. */
        UNKNOWN
    }

    /** Immutable ownership and aliasing facts for one graph value. */
    public record ValueStorage(
            int nodeId,
            StorageKind storageKind,
            AliasKnowledge aliasKnowledge) {
        public ValueStorage {
            if (nodeId < 0) {
                throw new IllegalArgumentException("nodeId must be non-negative");
            }
            Objects.requireNonNull(storageKind, "storageKind");
            Objects.requireNonNull(aliasKnowledge, "aliasKnowledge");
            if ((storageKind == StorageKind.BORROWED_INPUT)
                    != (aliasKnowledge == AliasKnowledge.NOT_APPLICABLE)) {
                throw new IllegalArgumentException(
                        "Borrowed inputs and output alias knowledge must be classified consistently");
            }
        }

        /** True only when the graph executor owns this value's handle lifecycle. */
        public boolean executorManagesHandle() {
            return storageKind == StorageKind.EXECUTOR_MANAGED_OUTPUT;
        }

        /** True only when the output is proven not to alias any input. */
        public boolean aliasingIsKnown() {
            return aliasKnowledge == AliasKnowledge.FRESH_STORAGE
                    || aliasKnowledge == AliasKnowledge.NOT_APPLICABLE;
        }

        /** True when this operation may share backing storage with an input. */
        public boolean mayAliasInput() {
            return aliasKnowledge == AliasKnowledge.MAY_ALIAS_INPUT;
        }
    }

    /** Immutable storage classifications indexed by deterministic graph node ID. */
    public record Result(List<ValueStorage> valuesByNodeId) {
        public Result {
            valuesByNodeId = List.copyOf(Objects.requireNonNull(valuesByNodeId, "valuesByNodeId"));
            if (valuesByNodeId.isEmpty()) {
                throw new IllegalArgumentException("Storage analysis requires at least one graph value");
            }
            for (int nodeId = 0; nodeId < valuesByNodeId.size(); nodeId++) {
                if (valuesByNodeId.get(nodeId).nodeId() != nodeId) {
                    throw new IllegalArgumentException(
                            "Storage classifications must be ordered by node ID");
                }
            }
        }

        public ValueStorage valueFor(int nodeId) {
            return valuesByNodeId.get(nodeId);
        }

        public int borrowedInputCount() {
            return (int) valuesByNodeId.stream()
                    .filter(value -> value.storageKind() == StorageKind.BORROWED_INPUT)
                    .count();
        }

        public int executorManagedOutputCount() {
            return valuesByNodeId.size() - borrowedInputCount();
        }

        /** Whether any output's alias relationship is not proven fresh. */
        public boolean hasUnknownOutputAliasing() {
            return valuesByNodeId.stream()
                    .anyMatch(value -> value.executorManagesHandle() && !value.aliasingIsKnown());
        }

        /** Whether any output is explicitly allowed to share storage with an input. */
        public boolean hasPotentialOutputAliasing() {
            return valuesByNodeId.stream().anyMatch(ValueStorage::mayAliasInput);
        }
    }
}
