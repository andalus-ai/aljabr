package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.DType;

/**
 * Diagnostic proposal for logical buffer slots, not an executable allocation plan.
 *
 * <p>Only executor-managed, uniquely backed, known-size values receive slots.
 * Any output with unknown or possible/known input aliasing disables sharing
 * throughout the graph: its lifetime could extend that of an earlier value.
 * Borrowed inputs never receive slots. Slot capacities are logical bytes, not
 * backend allocation sizes or alignment guarantees.</p>
 */
public final class GraphBufferSlotPlan {
    private GraphBufferSlotPlan() {
    }

    public static Result analyze(GraphStructureKey key, ComputeBackend backend) {
        Objects.requireNonNull(key, "key");
        Objects.requireNonNull(backend, "backend");
        GraphExecutionPlan execution = GraphExecutionPlan.from(key);
        GraphLivenessAnalysis.Result live = GraphLivenessAnalysis.analyze(key, execution);
        GraphValueStorageAnalysis.Result storage = GraphValueStorageAnalysis.analyze(key, backend);
        GraphMemoryEstimate.Result memory = GraphMemoryEstimate.analyze(key, execution, live, storage);
        GraphBufferReuseAnalysis.Result reuse = GraphBufferReuseAnalysis.analyze(key, execution, live, storage);

        boolean sharingAllowed = storage.valuesByNodeId().stream().noneMatch(value ->
                value.storageKind() == GraphValueStorageAnalysis.StorageKind.EXECUTOR_MANAGED_OUTPUT
                        && value.aliasKnowledge() != GraphValueStorageAnalysis.AliasKnowledge.UNIQUE_STORAGE);

        int[] slotByNode = new int[key.nodes().size()];
        Arrays.fill(slotByNode, -1);
        List<MutableSlot> slots = new ArrayList<>();
        for (int nodeId : execution.topologicalOrder()) {
            GraphValueStorageAnalysis.ValueStorage value = storage.valueFor(nodeId);
            GraphMemoryEstimate.ValueMemory size = memory.valueFor(nodeId);
            DType dtype = key.nodes().get(nodeId).outputDType();
            if (value.storageKind() != GraphValueStorageAnalysis.StorageKind.EXECUTOR_MANAGED_OUTPUT
                    || value.aliasKnowledge() != GraphValueStorageAnalysis.AliasKnowledge.UNIQUE_STORAGE
                    || size.logicalBytes().isEmpty() || dtype == null) {
                continue;
            }
            long bytes = size.logicalBytes().getAsLong();
            MutableSlot selected = null;
            if (sharingAllowed) {
                for (MutableSlot slot : slots) {
                    if (slot.dtype == dtype && slot.capacityBytes >= bytes
                            && reuse.assess(slot.lastNodeId, nodeId).eligible()) {
                        selected = slot;
                        break;
                    }
                }
            }
            if (selected == null) {
                selected = new MutableSlot(slots.size(), dtype, bytes, nodeId);
                slots.add(selected);
            } else {
                selected.lastNodeId = nodeId;
            }
            selected.nodeIds.add(nodeId);
            slotByNode[nodeId] = selected.id;
        }
        List<Slot> resultSlots = slots.stream()
                .map(slot -> new Slot(slot.id, slot.dtype, slot.capacityBytes, slot.nodeIds))
                .toList();
        return new Result(Arrays.stream(slotByNode).boxed().toList(), resultSlots, sharingAllowed);
    }

    private static final class MutableSlot {
        final int id;
        final DType dtype;
        final long capacityBytes;
        final List<Integer> nodeIds = new ArrayList<>();
        int lastNodeId;

        MutableSlot(int id, DType dtype, long capacityBytes, int lastNodeId) {
            this.id = id;
            this.dtype = dtype;
            this.capacityBytes = capacityBytes;
            this.lastNodeId = lastNodeId;
        }
    }

    /** Logical capacity and values assigned to one proposed slot. */
    public record Slot(int id, DType dtype, long capacityBytes, List<Integer> nodeIds) {
        public Slot {
            Objects.requireNonNull(dtype, "dtype");
            nodeIds = List.copyOf(nodeIds);
            if (id < 0 || capacityBytes < 0 || nodeIds.isEmpty()) {
                throw new IllegalArgumentException("Invalid buffer slot");
            }
        }
    }

    /** A node's slot ID is -1 when it has no eligible known-size allocation. */
    public record Result(List<Integer> slotByNodeId, List<Slot> slots, boolean sharingAllowed) {
        public Result {
            slotByNodeId = List.copyOf(slotByNodeId);
            slots = List.copyOf(slots);
        }

        public int slotFor(int nodeId) {
            return slotByNodeId.get(nodeId);
        }

        public int reusedValueCount() {
            return slots.stream().mapToInt(slot -> slot.nodeIds().size() - 1).sum();
        }
    }
}
