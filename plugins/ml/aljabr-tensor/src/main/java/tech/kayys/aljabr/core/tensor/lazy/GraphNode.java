package tech.kayys.aljabr.core.tensor.lazy;

import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.Shape;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.autograd.BackwardFunction;

import java.lang.reflect.Array;
import java.util.ArrayDeque;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;

/**
 * One value in a computation DAG. CONSTANT nodes reference caller-owned
 * materialized tensors; operation nodes describe forward work and an optional
 * local vector-Jacobian product.
 *
 * <p>Graph structure is immutable after construction. Materialization is
 * populated by the executor. This class does not own or release leaf tensors.</p>
 */
public final class GraphNode {

    private final OpType op;
    private final List<GraphNode> inputs;
    private final Object[] args;
    private final Shape outputShape;
    private final DType outputDType;
    private final BackwardFunction backwardFunction;
    private volatile Tensor materializedData;
    private volatile Object operationMetadata;
    private volatile Long maxReductionIndex;
    private int materializationLeaseCount;

    public GraphNode(OpType op, List<GraphNode> inputs, Object[] args, Shape outputShape, DType outputDType) {
        this(op, inputs, args, outputShape, outputDType, null);
    }

    public GraphNode(OpType op, List<GraphNode> inputs, Object[] args, Shape outputShape, DType outputDType,
            BackwardFunction backwardFunction) {
        this.op = Objects.requireNonNull(op, "op");
        this.inputs = List.copyOf(Objects.requireNonNull(inputs, "inputs"));
        this.args = copyArguments(Objects.requireNonNull(args, "args"));
        this.outputShape = Objects.requireNonNull(outputShape, "outputShape");
        this.outputDType = Objects.requireNonNull(outputDType, "outputDType");
        this.backwardFunction = backwardFunction;
        if (op == OpType.CONSTANT && !this.inputs.isEmpty()) {
            throw new IllegalArgumentException("A CONSTANT node cannot have inputs");
        }
    }

    public BackwardFunction getBackwardFunction() {
        return backwardFunction;
    }

    public boolean hasBackwardFunction() {
        return backwardFunction != null;
    }

    public static GraphNode constant(Tensor data) {
        Objects.requireNonNull(data, "data");
        GraphNode node = new GraphNode(OpType.CONSTANT, List.of(), new Object[0], data.shape(), data.dtype());
        node.setMaterializedData(data);
        return node;
    }

    public OpType getOp() {
        return op;
    }

    public List<GraphNode> getInputs() {
        return inputs;
    }

    /** Returns a defensive copy so callers cannot mutate recorded arguments. */
    public Object[] getArgs() {
        return copyArguments(args);
    }

    /**
     * Copies array-valued operation arguments so callers cannot mutate the
     * recorded graph structure through either the constructor input or a
     * returned argument snapshot. Non-array arguments are expected to be
     * immutable value objects or immutable references.
     */
    private static Object[] copyArguments(Object[] source) {
        Object[] copy = source.clone();
        for (int index = 0; index < copy.length; index++) {
            copy[index] = copyArrayArgument(copy[index]);
        }
        return copy;
    }

    private static Object copyArrayArgument(Object argument) {
        if (argument == null || !argument.getClass().isArray()) {
            return argument;
        }

        int length = Array.getLength(argument);
        Class<?> componentType = argument.getClass().getComponentType();
        Object copy = Array.newInstance(componentType, length);
        if (componentType.isPrimitive()) {
            System.arraycopy(argument, 0, copy, 0, length);
            return copy;
        }

        for (int index = 0; index < length; index++) {
            Array.set(copy, index, copyArrayArgument(Array.get(argument, index)));
        }
        return copy;
    }

    public Shape getOutputShape() {
        return outputShape;
    }

    public DType getOutputDType() {
        return outputDType;
    }

    public Tensor getMaterializedData() {
        return materializedData;
    }

    /**
     * Returns the first winning logical flat index recorded by a global MAX
     * reduction, or {@code null} when this node has no indexed reduction result.
     */
    public Long getMaxReductionIndex() {
        return maxReductionIndex;
    }

    /**
     * Records backend-produced MAX metadata on its owning graph node.
     * The index is graph metadata, not a tensor input or caller-owned resource.
     */
    public synchronized void setMaxReductionIndex(long index) {
        if (op != OpType.MAX) {
            throw new IllegalStateException("Winning-index metadata is only valid for MAX nodes");
        }
        if (index < 0) {
            throw new IllegalArgumentException("Maximum index must be non-negative");
        }
        if (maxReductionIndex != null && maxReductionIndex.longValue() != index) {
            throw new IllegalStateException("MAX winning index is already recorded");
        }
        maxReductionIndex = index;
    }

    public void setMaterializedData(Tensor materializedData) {
        this.materializedData = Objects.requireNonNull(materializedData, "materializedData");
    }

    /**
     * Attaches non-tensor runtime metadata produced by forward execution and
     * consumed by the operation's VJP. Metadata is immutable by convention
     * and is not part of tensor/storage ownership.
     */
    public void setOperationMetadata(Object operationMetadata) {
        this.operationMetadata = Objects.requireNonNull(operationMetadata, "operationMetadata");
    }

    public Object getOperationMetadata() {
        return operationMetadata;
    }

    /**
     * Returns operation arguments with runtime metadata appended when present.
     * The returned array is always independent of the node's stored arguments.
     */
    public Object[] getBackwardArguments() {
        Object metadata = operationMetadata;
        if (metadata == null) {
            return getArgs();
        }
        Object[] arguments = java.util.Arrays.copyOf(args, args.length + 1);
        arguments[args.length] = metadata;
        return arguments;
    }

    /** Per-output winner metadata for an axis-wise MAX reduction. */
    public record AxisMaxReductionMetadata(int axis, boolean keepDim, long[] winningIndices) {
        public AxisMaxReductionMetadata {
            if (axis < 0) throw new IllegalArgumentException("Reduction axis must be non-negative");
            winningIndices = Objects.requireNonNull(winningIndices, "winningIndices").clone();
            for (long index : winningIndices) {
                if (index < 0) throw new IllegalArgumentException("Winning indices must be non-negative");
            }
        }

        @Override
        public long[] winningIndices() {
            return winningIndices.clone();
        }
    }

    /** First-winner metadata for a global MAX reduction. */
    public record MaxReductionMetadata(long winningIndex) {
        public MaxReductionMetadata {
            if (winningIndex < 0) {
                throw new IllegalArgumentException("Maximum index must be non-negative");
            }
        }
    }

    /**
     * Clears a value installed by a failed evaluation attempt, but only when
     * the node still references the exact tensor produced by that attempt.
     *
     * @return true when the expected materialization was cleared
     */
    boolean clearMaterializedData(Tensor expected) {
        if (op == OpType.CONSTANT) {
            return false;
        }
        synchronized (this) {
            if (materializedData != expected) {
                return false;
            }
            materializedData = null;
            operationMetadata = null;
            return true;
        }
    }

    
    /**
     * Pins this operation node's materialization for one live lazy graph.
     * CONSTANT nodes are borrowed leaves and are deliberately not leased.
     */
    synchronized void acquireMaterializationLease() {
        if (op != OpType.CONSTANT) {
            materializationLeaseCount++;
        }
    }

    /**
     * Releases one graph pin and detaches the cached output when the final
     * graph no longer depends on this node. The caller owns releasing the
     * returned tensor outside the node monitor.
     */
    synchronized Tensor releaseMaterializationLease() {
        if (op == OpType.CONSTANT) {
            return null;
        }
        if (materializationLeaseCount <= 0) {
            throw new IllegalStateException("No materialization lease is held for this graph node");
        }
        materializationLeaseCount--;
        if (materializationLeaseCount != 0) {
            return null;
        }
        Tensor materialized = materializedData;
        materializedData = null;
        maxReductionIndex = null;
        operationMetadata = null;
        return materialized;
    }

    synchronized int materializationLeaseCount() {
        return materializationLeaseCount;
    }

    public boolean isEvaluated() {
        return materializedData != null;
    }

    /**
     * Returns whether any leaf in this graph currently requires gradients.
     *
     * <p>Use an identity-based iterative traversal: graphs may be deep and may
     * contain heavily shared subgraphs. Recursive traversal can overflow the
     * Java stack and revisit the same shared nodes exponentially many times.</p>
     */
    public boolean requiresGrad() {
        ArrayDeque<GraphNode> pending = new ArrayDeque<>();
        IdentityHashMap<GraphNode, Boolean> visited = new IdentityHashMap<>();
        pending.push(this);

        while (!pending.isEmpty()) {
            GraphNode current = pending.pop();
            if (visited.put(current, Boolean.TRUE) != null) {
                continue;
            }

            if (current.op == OpType.CONSTANT) {
                Tensor data = current.materializedData;
                if (data != null && data.requiresGrad()) {
                    return true;
                }
                continue;
            }

            for (GraphNode input : current.inputs) {
                pending.push(input);
            }
        }
        return false;
    }
}
