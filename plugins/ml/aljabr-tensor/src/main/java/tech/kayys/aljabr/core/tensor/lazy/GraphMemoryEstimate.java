package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.OptionalLong;

import tech.kayys.aljabr.core.tensor.DType;

/**
 * Estimates logical tensor-value storage for a graph, independently of any backend.
 *
 * <p>The estimate is derived from declared output shapes and dtypes. It is not
 * a physical allocation forecast: it excludes allocator alignment, workspaces,
 * temporary kernel storage, backend layout changes and storage shared through
 * views or aliases. Borrowed inputs are included in live-value totals but are
 * reported separately from executor-managed outputs.</p>
 *
 * <p>If a shape is dynamic/invalid, a quantized element count is not block
 * aligned, or arithmetic overflows, that value's size is unknown. Any unknown
 * value live at a step makes the peak live-byte estimate unknown rather than
 * silently understating it.</p>
 */
public final class GraphMemoryEstimate {

    private GraphMemoryEstimate() {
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

        GraphExecutionPlan expected = GraphExecutionPlan.from(key);
        if (!expected.equals(plan)) {
            throw new IllegalArgumentException("Execution plan does not match graph structure key");
        }
        if (liveness.executionStepCount() != key.nodes().size()
                || liveness.rootNodeId() != key.rootId()
                || storage.valuesByNodeId().size() != key.nodes().size()) {
            throw new IllegalArgumentException("Memory estimate inputs do not describe the same graph");
        }

        List<ValueMemory> values = new ArrayList<>(key.nodes().size());
        for (int nodeId = 0; nodeId < key.nodes().size(); nodeId++) {
            GraphStructureKey.Node node = key.nodes().get(nodeId);
            GraphValueStorageAnalysis.ValueStorage ownership = storage.valueFor(nodeId);
            values.add(new ValueMemory(nodeId, estimateBytes(node.outputShape(), node.outputDType()),
                    ownership.storageKind(), liveness.intervalFor(nodeId)));
        }
        return new Result(values, liveness.executionStepCount());
    }

    private static OptionalLong estimateBytes(List<Long> shape, DType dtype) {
        if (shape == null || dtype == null) {
            return OptionalLong.empty();
        }
        try {
            long elements = 1;
            for (Long dimension : shape) {
                if (dimension == null || dimension < 0) {
                    return OptionalLong.empty();
                }
                elements = Math.multiplyExact(elements, dimension);
            }
            return OptionalLong.of(dtype.memoryFootprintBytes(elements));
        } catch (ArithmeticException | IllegalArgumentException exception) {
            return OptionalLong.empty();
        }
    }

    /** Logical size and lifetime metadata for one graph value. */
    public record ValueMemory(
            int nodeId,
            OptionalLong logicalBytes,
            GraphValueStorageAnalysis.StorageKind storageKind,
            GraphLivenessAnalysis.LiveInterval liveInterval) {
        public ValueMemory {
            if (nodeId < 0) {
                throw new IllegalArgumentException("nodeId must be non-negative");
            }
            Objects.requireNonNull(logicalBytes, "logicalBytes");
            Objects.requireNonNull(storageKind, "storageKind");
            Objects.requireNonNull(liveInterval, "liveInterval");
            if (liveInterval.nodeId() != nodeId) {
                throw new IllegalArgumentException("Value memory and liveness node IDs must match");
            }
        }
    }

    /** Immutable logical memory estimates for a validated graph. */
    public record Result(List<ValueMemory> valuesByNodeId, int executionStepCount) {
        public Result {
            valuesByNodeId = List.copyOf(Objects.requireNonNull(valuesByNodeId, "valuesByNodeId"));
            if (executionStepCount <= 0 || valuesByNodeId.size() != executionStepCount) {
                throw new IllegalArgumentException("Invalid graph memory estimate dimensions");
            }
            for (int nodeId = 0; nodeId < valuesByNodeId.size(); nodeId++) {
                if (valuesByNodeId.get(nodeId).nodeId() != nodeId) {
                    throw new IllegalArgumentException("Value memory entries must be ordered by node ID");
                }
            }
        }

        public ValueMemory valueFor(int nodeId) {
            return valuesByNodeId.get(nodeId);
        }

        /** Sum of known logical bytes for executor-managed outputs, if complete. */
        public OptionalLong totalManagedOutputBytes() {
            long total = 0;
            try {
                for (ValueMemory value : valuesByNodeId) {
                    if (value.storageKind() == GraphValueStorageAnalysis.StorageKind.EXECUTOR_MANAGED_OUTPUT) {
                        if (value.logicalBytes().isEmpty()) {
                            return OptionalLong.empty();
                        }
                        total = Math.addExact(total, value.logicalBytes().getAsLong());
                    }
                }
                return OptionalLong.of(total);
            } catch (ArithmeticException exception) {
                return OptionalLong.empty();
            }
        }

        /**
         * Peak sum of logical bytes across inclusive live intervals, including
         * borrowed inputs. Empty means at least one live value has unknown size
         * or the sum overflows; it never returns a misleading partial peak.
         */
        public OptionalLong peakLiveLogicalBytes() {
            long peak = 0;
            try {
                for (int step = 0; step < executionStepCount; step++) {
                    long liveBytes = 0;
                    for (ValueMemory value : valuesByNodeId) {
                        GraphLivenessAnalysis.LiveInterval interval = value.liveInterval();
                        if (interval.startStep() <= step && interval.endStep() >= step) {
                            if (value.logicalBytes().isEmpty()) {
                                return OptionalLong.empty();
                            }
                            liveBytes = Math.addExact(liveBytes, value.logicalBytes().getAsLong());
                        }
                    }
                    peak = Math.max(peak, liveBytes);
                }
                return OptionalLong.of(peak);
            } catch (ArithmeticException exception) {
                return OptionalLong.empty();
            }
        }

        public long unknownSizeValueCount() {
            return valuesByNodeId.stream().filter(value -> value.logicalBytes().isEmpty()).count();
        }
    }
}
