package tech.kayys.aljabr.core.tensor.lazy;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.autograd.AutogradContext;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;

/**
 * Evaluates GraphNode DAGs using reusable, backend-independent execution plans.
 * @author bhangun
 */
public class GraphExecutor {

    private final ComputeBackend backend;
    private final GraphExecutionPlanCache planCache;

    public GraphExecutor(ComputeBackend backend) {
        this(backend, GraphExecutionPlanCache.DEFAULT_CAPACITY);
    }

    /** Creates an executor with a configurable per-instance execution-plan cache. */
    public GraphExecutor(ComputeBackend backend, int planCacheCapacity) {
        this.backend = backend;
        this.planCache = new GraphExecutionPlanCache(planCacheCapacity);
    }

    public Tensor evaluate(GraphNode root) {
        if (root.isEvaluated()) {
            return root.getMaterializedData();
        }

        List<GraphNode> topoOrder = executionOrder(root);

        List<GraphNode> materializedNodes = new ArrayList<>();
        List<Tensor> materializedTensors = new ArrayList<>();
        try {
            for (GraphNode node : topoOrder) {
                if (!node.isEvaluated()) {
                    Tensor result = executeNode(node);
                    if (result == null) {
                        throw new IllegalStateException(
                                "Backend returned null while evaluating operation " + node.getOp());
                    }
                    node.setMaterializedData(result);
                    materializedNodes.add(node);
                    materializedTensors.add(result);
                }
            }
            return root.getMaterializedData();
        } catch (RuntimeException | Error failure) {
            // Roll back only outputs created by this attempt. Previously cached
            // nodes and caller-owned CONSTANT tensors remain untouched.
            for (int index = materializedTensors.size() - 1; index >= 0; index--) {
                GraphNode node = materializedNodes.get(index);
                Tensor tensor = materializedTensors.get(index);
                if (node.clearMaterializedData(tensor)) {
                    try {
                        tensor.release();
                    } catch (RuntimeException | Error cleanupFailure) {
                        failure.addSuppressed(cleanupFailure);
                    }
                }
            }
            throw failure;
        }
    }

    /**
     * Executes reverse-mode differentiation for a materialized graph.
     *
     * <p>The supplied output gradient is borrowed. Contributions for differentiable
     * CONSTANT leaves are accumulated by Tensor identity and published only after
     * the complete VJP traversal and gradient preparation succeed. Published
     * gradients become owned by their leaf tensors. Intermediate and staged
     * gradient tensors are released by this executor.</p>
     *
     * @throws IllegalArgumentException when the seed shape does not match the output
     * @throws UnsupportedOperationException when a differentiable operation has no VJP
     */
    public void backward(GraphNode root, Tensor outputGradient) {
        if (!root.requiresGrad()) {
            return;
        }
        if (!root.getOutputShape().equals(outputGradient.shape())) {
            throw new IllegalArgumentException("Output gradient shape " + outputGradient.shape()
                    + " does not match graph output shape " + root.getOutputShape());
        }
        if (!root.isEvaluated()) {
            evaluate(root);
        }

        List<GraphNode> topoOrder = executionOrder(root);
        java.util.IdentityHashMap<GraphNode, Tensor> gradients = new java.util.IdentityHashMap<>();
        // Leaf contributions are staged by Tensor identity. Different CONSTANT
        // graph nodes may refer to the same leaf (for example x.mul(x)).
        java.util.IdentityHashMap<Tensor, Tensor> leafGradients = new java.util.IdentityHashMap<>();

        try (AutogradContext.Scope ignored = AutogradContext.pauseRecording()) {
            Throwable backwardFailure = null;
            try {
                gradients.put(root, outputGradient.add(0.0f));
                for (int index = topoOrder.size() - 1; index >= 0; index--) {
                    GraphNode node = topoOrder.get(index);
                    Tensor gradient = gradients.remove(node);
                    if (gradient == null) {
                        continue;
                    }

                    if (node.getOp() == OpType.CONSTANT) {
                        Tensor leaf = node.getMaterializedData();
                        if (leaf != null && leaf.requiresGrad()) {
                            accumulateLeafGradient(leafGradients, leaf, gradient);
                        } else {
                            gradient.release();
                        }
                        continue;
                    }

                    if (!node.requiresGrad()) {
                        gradient.release();
                        continue;
                    }
                    if (!node.hasBackwardFunction()) {
                        gradient.release();
                        throw new UnsupportedOperationException(
                                "No autograd rule registered for operation " + node.getOp());
                    }

                    List<Tensor> inputValues = node.getInputs().stream()
                            .map(GraphNode::getMaterializedData)
                            .toList();
                    Tensor[] inputGradients;
                    Object[] backwardArguments = node.getArgs();
                    if (node.getOp() == OpType.MAX) {
                        Object metadata = node.getOperationMetadata();
                        if (metadata == null && node.getMaxReductionIndex() != null) {
                            metadata = new GraphNode.MaxReductionMetadata(node.getMaxReductionIndex());
                        }
                        if (metadata instanceof GraphNode.AxisMaxReductionMetadata axisMetadata) {
                            backwardArguments = new Object[] {
                                    axisMetadata.axis(), axisMetadata.keepDim(), axisMetadata
                            };
                        } else if (metadata instanceof GraphNode.MaxReductionMetadata globalMetadata) {
                            backwardArguments = new Object[] { globalMetadata.winningIndex() };
                        } else {
                            UnsupportedOperationException unsupported = new UnsupportedOperationException(
                                    "MAX backward requires backend indexed-reduction support");
                            releaseAfterFailure(unsupported, gradient);
                            throw unsupported;
                        }
                    }
                    try {
                        inputGradients = node.getBackwardFunction().apply(
                                node.getMaterializedData(), gradient, inputValues, backwardArguments);
                    } catch (RuntimeException | Error failure) {
                        releaseAfterFailure(failure, gradient);
                        throw failure;
                    }
                    Throwable nodeFailure = null;
                    try {
                        if (inputGradients == null || inputGradients.length != node.getInputs().size()) {
                            throw new IllegalStateException("Backward rule for " + node.getOp()
                                    + " must return one gradient slot per input");
                        }

                        // Validate every contribution before transferring any ownership.
                        for (int i = 0; i < inputGradients.length; i++) {
                            Tensor contribution = inputGradients[i];
                            if (contribution != null
                                    && !node.getInputs().get(i).getOutputShape().equals(contribution.shape())) {
                                throw new IllegalArgumentException("Backward rule for " + node.getOp()
                                        + " returned gradient shape " + contribution.shape()
                                        + " for input shape " + node.getInputs().get(i).getOutputShape()
                                        + "; broadcasting gradients are not yet supported");
                            }
                        }

                        for (int i = 0; i < inputGradients.length; i++) {
                            Tensor contribution = inputGradients[i];
                            if (contribution == null) {
                                continue;
                            }
                            GraphNode input = node.getInputs().get(i);
                            // Transfer responsibility before cleanup can throw; the
                            // accumulation path guarantees it consumes the contribution.
                            inputGradients[i] = null;
                            if (input.requiresGrad()) {
                                accumulate(gradients, input, contribution);
                            } else {
                                contribution.release();
                            }
                        }
                    } catch (RuntimeException | Error failure) {
                        nodeFailure = failure;
                        throw failure;
                    } finally {
                        if (nodeFailure == null) {
                            releaseAll(inputGradients, gradient);
                        } else {
                            releaseAfterFailure(nodeFailure, inputGradients, gradient);
                        }
                    }
                }

                // No leaf is mutated until every VJP and every merge with an
                // existing leaf gradient has completed successfully.
                publishLeafGradients(leafGradients);
            } catch (RuntimeException | Error failure) {
                backwardFailure = failure;
                throw failure;
            } finally {
                try {
                    Tensor[] remainingGraphGradients = gradients.values().toArray(Tensor[]::new);
                    if (backwardFailure == null) {
                        releaseAll(remainingGraphGradients);
                    } else {
                        releaseAfterFailure(backwardFailure, remainingGraphGradients);
                    }
                } finally {
                    gradients.clear();
                    Tensor[] stagedLeafGradients = leafGradients.values().toArray(Tensor[]::new);
                    if (backwardFailure == null) {
                        releaseAll(stagedLeafGradients);
                    } else {
                        releaseAfterFailure(backwardFailure, stagedLeafGradients);
                    }
                    leafGradients.clear();
                }
            }
        }
    }

    private static void accumulateLeafGradient(
            java.util.IdentityHashMap<Tensor, Tensor> gradients,
            Tensor leaf,
            Tensor contribution) {
        Tensor previous = gradients.get(leaf);
        if (previous == null) {
            gradients.put(leaf, contribution);
            return;
        }
        Tensor accumulated;
        try {
            accumulated = previous.add(contribution);
        } catch (RuntimeException | Error computationFailure) {
            releaseAfterFailure(computationFailure, contribution);
            throw computationFailure;
        }
        gradients.put(leaf, accumulated);
        releaseAll(previous, contribution);
    }

    /**
     * Prepares every replacement before publishing any of them. Tensor.setGrad
     * transfers ownership of the replacement and may then fail while releasing
     * the previous gradient; that resource-cleanup edge is distinct from a VJP
     * failure and cannot be rolled back after ownership has transferred.
     */
    private static void publishLeafGradients(
            java.util.IdentityHashMap<Tensor, Tensor> stagedGradients) {
        java.util.IdentityHashMap<Tensor, Tensor> replacements = new java.util.IdentityHashMap<>();
        try {
            for (java.util.Map.Entry<Tensor, Tensor> entry : stagedGradients.entrySet()) {
                Tensor previous = entry.getKey().grad();
                Tensor replacement = previous == null
                        ? entry.getValue().add(0.0f)
                        : previous.add(entry.getValue());
                replacements.put(entry.getKey(), replacement);
            }

            java.util.Iterator<java.util.Map.Entry<Tensor, Tensor>> iterator =
                    replacements.entrySet().iterator();
            while (iterator.hasNext()) {
                java.util.Map.Entry<Tensor, Tensor> entry = iterator.next();
                Tensor leaf = entry.getKey();
                Tensor replacement = entry.getValue();
                // Remove before calling setGrad: DefaultTensor installs the new
                // value before releasing the previous one, so it may throw after
                // ownership has already transferred.
                iterator.remove();
                try {
                    leaf.setGrad(replacement);
                } catch (RuntimeException | Error failure) {
                    if (leaf.grad() != replacement) {
                        releaseAfterFailure(failure, replacement);
                    }
                    throw failure;
                }
            }
        } catch (RuntimeException | Error failure) {
            releaseAfterFailure(failure, replacements.values().toArray(Tensor[]::new));
            throw failure;
        }
    }

    private static void accumulate(
            java.util.IdentityHashMap<GraphNode, Tensor> gradients,
            GraphNode node,
            Tensor contribution) {
        Tensor previous = gradients.get(node);
        if (previous == null) {
            gradients.put(node, contribution);
            return;
        }
        Tensor accumulated;
        try {
            accumulated = previous.add(contribution);
        } catch (RuntimeException | Error computationFailure) {
            try {
                contribution.release();
            } catch (RuntimeException | Error cleanupFailure) {
                computationFailure.addSuppressed(cleanupFailure);
            }
            throw computationFailure;
        }
        // Publish the replacement before cleanup: if either release fails,
        // the map still owns the accumulated gradient and can clean it up.
        gradients.put(node, accumulated);
        releaseAll(previous, contribution);
    }

    private static void releaseAfterFailure(Throwable failure, Tensor tensor) {
        releaseAfterFailure(failure, new Tensor[] { tensor });
    }

    private static void releaseAfterFailure(Throwable failure, Tensor[] tensors, Tensor additional) {
        Tensor[] all = tensors == null
                ? new Tensor[] { additional }
                : java.util.Arrays.copyOf(tensors, tensors.length + 1);
        if (tensors != null) {
            all[tensors.length] = additional;
        }
        releaseAfterFailure(failure, all);
    }

    private static void releaseAfterFailure(Throwable failure, Tensor... tensors) {
        try {
            releaseAll(tensors);
        } catch (RuntimeException | Error cleanupFailure) {
            failure.addSuppressed(cleanupFailure);
        }
    }

    /**
     * Attempts every release even when an earlier tensor fails cleanup.
     * The first failure is propagated and subsequent failures are suppressed.
     */
    static void releaseAll(Tensor... tensors) {
        Throwable failure = null;
        if (tensors != null) {
            for (Tensor tensor : tensors) {
                if (tensor == null) {
                    continue;
                }
                try {
                    tensor.release();
                } catch (RuntimeException | Error cleanupFailure) {
                    if (failure == null) {
                        failure = cleanupFailure;
                    } else {
                        failure.addSuppressed(cleanupFailure);
                    }
                }
            }
        }
        if (failure instanceof RuntimeException runtimeFailure) {
            throw runtimeFailure;
        }
        if (failure instanceof Error errorFailure) {
            throw errorFailure;
        }
    }

    private static void releaseAll(Tensor[] tensors, Tensor additional) {
        if (tensors == null) {
            releaseAll(additional);
            return;
        }
        Tensor[] all = java.util.Arrays.copyOf(tensors, tensors.length + 1);
        all[tensors.length] = additional;
        releaseAll(all);
    }

    /**
     * Resolves a cached structural plan against this graph instance.
     *
     * <p>The cached plan contains only breadth-first node IDs. This method
     * creates a fresh graph-local binding on every execution, so cached plans
     * never retain or transfer ownership of graph nodes or tensors. Graphs
     * with unsupported structural arguments use the iterative uncached path.</p>
     */
    private List<GraphNode> executionOrder(GraphNode root) {
        java.util.Optional<GraphStructureKey> key = GraphStructureKey.from(root);
        if (key.isEmpty()) {
            List<GraphNode> fallback = new ArrayList<>();
            buildTopoOrder(root, fallback);
            return fallback;
        }

        GraphExecutionPlan plan = planCache.getOrCompile(key.get());
        List<GraphNode> breadthFirst = breadthFirstNodes(root);
        if (breadthFirst.size() != key.get().nodes().size()) {
            throw new IllegalStateException("Graph changed while its execution plan was being bound");
        }

        List<GraphNode> ordered = new ArrayList<>(plan.topologicalOrder().size());
        for (int nodeId : plan.topologicalOrder()) {
            ordered.add(breadthFirst.get(nodeId));
        }
        return ordered;
    }

    private static List<GraphNode> breadthFirstNodes(GraphNode root) {
        IdentityHashMap<GraphNode, Integer> ids = new IdentityHashMap<>();
        ArrayDeque<GraphNode> pending = new ArrayDeque<>();
        List<GraphNode> ordered = new ArrayList<>();
        ids.put(root, 0);
        ordered.add(root);
        pending.add(root);

        while (!pending.isEmpty()) {
            GraphNode current = pending.remove();
            for (GraphNode input : current.getInputs()) {
                if (!ids.containsKey(input)) {
                    ids.put(input, ordered.size());
                    ordered.add(input);
                    pending.add(input);
                }
            }
        }
        return ordered;
    }

    /**
     * Builds a dependency-first order without using the Java call stack.
     *
     * <p>Identity-based visitation preserves DAG sharing and avoids treating
     * structurally equal but distinct graph nodes as the same node.</p>
     */
    private void buildTopoOrder(GraphNode root, List<GraphNode> topoOrder) {
        IdentityHashMap<GraphNode, Boolean> visited = new IdentityHashMap<>();
        ArrayDeque<TraversalFrame> pending = new ArrayDeque<>();
        visited.put(root, Boolean.TRUE);
        pending.push(new TraversalFrame(root));

        while (!pending.isEmpty()) {
            TraversalFrame frame = pending.peek();
            List<GraphNode> inputs = frame.node().getInputs();

            if (frame.nextInputIndex() < inputs.size()) {
                GraphNode input = inputs.get(frame.nextInputIndex());
                frame.advance();
                if (visited.put(input, Boolean.TRUE) == null) {
                    pending.push(new TraversalFrame(input));
                }
            } else {
                pending.pop();
                topoOrder.add(frame.node());
            }
        }
    }

    private static final class TraversalFrame {
        private final GraphNode node;
        private int nextInputIndex;

        private TraversalFrame(GraphNode node) {
            this.node = node;
        }

        private GraphNode node() {
            return node;
        }

        private int nextInputIndex() {
            return nextInputIndex;
        }

        private void advance() {
            nextInputIndex++;
        }
    }

    private Tensor executeNode(GraphNode node) {
        List<GraphNode> inputs = node.getInputs();
        Object[] args = node.getArgs();

        return switch (node.getOp()) {
            case CONSTANT -> throw new IllegalStateException("CONSTANT node should already be evaluated.");

            // Arithmetic
            case ADD -> backend.add(inputs.get(0).getMaterializedData(), inputs.get(1).getMaterializedData());
            case SUB -> backend.sub(inputs.get(0).getMaterializedData(), inputs.get(1).getMaterializedData());
            case MUL -> backend.mul(inputs.get(0).getMaterializedData(), inputs.get(1).getMaterializedData());
            case BLEND -> backend.blend(inputs.get(0).getMaterializedData(),
                    inputs.get(1).getMaterializedData(), inputs.get(2).getMaterializedData());
            case WHERE -> backend.where(inputs.get(0).getMaterializedData(),
                    inputs.get(1).getMaterializedData(), inputs.get(2).getMaterializedData());
            case DIV -> backend.div(inputs.get(0).getMaterializedData(), inputs.get(1).getMaterializedData());
            case ADD_SCALAR -> backend.addScalar(inputs.get(0).getMaterializedData(), (float) args[0]);
            case MUL_SCALAR -> backend.mul(inputs.get(0).getMaterializedData(), (float) args[0]);
            case DIV_SCALAR -> backend.div(inputs.get(0).getMaterializedData(), (float) args[0]);

            // Matmul
            case MATMUL -> backend.matmul(inputs.get(0).getMaterializedData(), inputs.get(1).getMaterializedData());

            // Shape
            case RESHAPE -> backend.reshape(inputs.get(0).getMaterializedData(), (long[]) args[0]);
            case SLICE -> backend.slice(inputs.get(0).getMaterializedData(), (long[]) args[0], (long[]) args[1]);
            case INDEX_SELECT -> backend.indexSelect(inputs.get(0).getMaterializedData(), (int) args[0],
                    inputs.get(1).getMaterializedData());
            case INDEX_ADD -> backend.indexAdd(inputs.get(0).getMaterializedData(), (int) args[0],
                    inputs.get(1).getMaterializedData(), inputs.get(2).getMaterializedData());
            case CAT -> backend.cat(inputs.stream().map(GraphNode::getMaterializedData).toList(),
                    (int) args[0]);
            case FLATTEN -> backend.flatten(inputs.get(0).getMaterializedData());
            case UNSQUEEZE -> backend.unsqueeze(inputs.get(0).getMaterializedData(), (int) args[0]);
            case SQUEEZE -> backend.squeeze(inputs.get(0).getMaterializedData());
            case TRANSPOSE -> {
                if (args.length == 0)
                    yield backend.transpose(inputs.get(0).getMaterializedData());
                yield backend.transpose(inputs.get(0).getMaterializedData(), (int) args[0], (int) args[1]);
            }

            // Activations
            case RELU -> backend.relu(inputs.get(0).getMaterializedData());
            case SILU -> backend.silu(inputs.get(0).getMaterializedData());
            case SIGMOID -> backend.sigmoid(inputs.get(0).getMaterializedData());
            case TANH -> backend.tanh(inputs.get(0).getMaterializedData());
            case GELU -> backend.gelu(inputs.get(0).getMaterializedData());
            case SOFTPLUS -> backend.softplus(inputs.get(0).getMaterializedData());

            // Math
            case POW -> backend.pow(inputs.get(0).getMaterializedData(), (float) args[0]);
            case ABS -> backend.abs(inputs.get(0).getMaterializedData());
            case SQRT -> backend.sqrt(inputs.get(0).getMaterializedData());
            case EXP -> backend.exp(inputs.get(0).getMaterializedData());
            case LOG -> backend.log(inputs.get(0).getMaterializedData());

            // Reductions
            case SUM -> {
                if (args.length == 0)
                    yield backend.sum(inputs.get(0).getMaterializedData());
                yield backend.sum(inputs.get(0).getMaterializedData(), (int) args[0], (boolean) args[1]);
            }
            case MEAN -> {
                if (args.length == 0)
                    yield backend.mean(inputs.get(0).getMaterializedData());
                yield backend.mean(inputs.get(0).getMaterializedData(), (int) args[0], (boolean) args[1]);
            }
            case MAX -> {
                Tensor input = inputs.get(0).getMaterializedData();
                if (args.length >= 2) {
                    if (!node.requiresGrad()) {
                        yield backend.max(input, (int) args[0], (boolean) args[1]);
                    }
                    try {
                        tech.kayys.aljabr.core.backend.ComputeBackend.AxisMaxReductionResult reduction =
                                backend.maxWithIndex(input, (int) args[0], (boolean) args[1]);
                        node.setOperationMetadata(new GraphNode.AxisMaxReductionMetadata(
                                reduction.axis(), reduction.keepDim(), reduction.winningIndices()));
                        yield reduction.values();
                    } catch (UnsupportedOperationException unsupported) {
                        // Forward-only fallback for providers without indexed axis reductions.
                        yield backend.max(input, (int) args[0], (boolean) args[1]);
                    }
                }
                try {
                    tech.kayys.aljabr.core.backend.ComputeBackend.MaxReductionResult reduction =
                            backend.maxWithIndex(input);
                    node.setOperationMetadata(new GraphNode.MaxReductionMetadata(reduction.index()));
                    yield reduction.values();
                } catch (UnsupportedOperationException unsupported) {
                    // Preserve forward compatibility for providers that have
                    // not implemented indexed maximum; their MAX VJP remains unavailable.
                    yield backend.max(input);
                }
            }

            // Normalization
            case SOFTMAX -> {
                if (args.length == 0)
                    yield backend.softmax(inputs.get(0).getMaterializedData());
                yield backend.softmax(inputs.get(0).getMaterializedData(), (int) args[0]);
            }
            case LOG_SOFTMAX -> backend.logSoftmax(inputs.get(0).getMaterializedData(), (int) args[0]);
            case LAYER_NORM -> {
                Tensor weight = inputs.size() > 1 ? inputs.get(1).getMaterializedData() : null;
                Tensor bias = inputs.size() > 2 ? inputs.get(2).getMaterializedData() : null;
                yield backend.layerNorm(inputs.get(0).getMaterializedData(), (long[]) args[0], weight, bias,
                        (float) args[1]);
            }
            case RMS_NORM -> {
                Tensor weight = inputs.size() > 1 ? inputs.get(1).getMaterializedData() : null;
                yield backend.rmsNorm(inputs.get(0).getMaterializedData(), weight, (float) args[0]);
            }
            case BATCH_NORM -> backend.batchNorm(inputs.get(0).getMaterializedData(),
                    inputs.get(1).getMaterializedData(), inputs.get(2).getMaterializedData(),
                    inputs.get(3).getMaterializedData(), inputs.get(4).getMaterializedData(),
                    (boolean) args[0], (float) args[1], (float) args[2]);

            // NN Layers
            case ATTENTION -> backend.attention(inputs.get(0).getMaterializedData(),
                    inputs.get(1).getMaterializedData(), inputs.get(2).getMaterializedData());
            case CONV2D -> {
                Tensor weight = inputs.size() > 1 ? inputs.get(1).getMaterializedData() : null;
                Tensor bias = inputs.size() > 2 ? inputs.get(2).getMaterializedData() : null;
                yield backend.conv2d(inputs.get(0).getMaterializedData(), weight, bias, (int) args[0], (int) args[1],
                        (int) args[2], (int) args[3]);
            }
            case MAX_POOL_2D ->
                backend.maxPool2d(inputs.get(0).getMaterializedData(), (int) args[0], (int) args[1], (int) args[2]);
            case ADAPTIVE_AVG_POOL_2D ->
                backend.adaptiveAvgPool2d(inputs.get(0).getMaterializedData(), (int) args[0], (int) args[1]);
            case UPSAMPLE_NEAREST_2D ->
                backend.upsampleNearest2d(inputs.get(0).getMaterializedData(), (int) args[0], (int) args[1]);
            case DROPOUT -> backend.dropout(inputs.get(0).getMaterializedData(), (float) args[0], (boolean) args[1]);
            case EMBEDDING -> backend.embedding(inputs.get(1).getMaterializedData(),
                    inputs.get(0).getMaterializedData(), (long) args[0]);

            // Loss
            case CROSS_ENTROPY ->
                backend.crossEntropy(inputs.get(0).getMaterializedData(), inputs.get(1).getMaterializedData());
            case BINARY_CROSS_ENTROPY ->
                backend.binaryCrossEntropy(inputs.get(0).getMaterializedData(), inputs.get(1).getMaterializedData());

            // Device & Types
            case CAST ->
                backend.cast(inputs.get(0).getMaterializedData(), (tech.kayys.aljabr.core.tensor.DType) args[0]);
            case TO -> backend.to(inputs.get(0).getMaterializedData(),
                    (tech.kayys.aljabr.core.tensor.DeviceType) args[0]);
            case ZEROS_LIKE -> backend.zerosLike(inputs.get(0).getMaterializedData());

            default ->
                throw new UnsupportedOperationException("GraphExecutor does not yet support op: " + node.getOp());
        };
    }
}
