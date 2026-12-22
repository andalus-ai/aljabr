package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Set;
import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.Shape;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.core.tensor.lazy.GraphExecutor;
import tech.kayys.aljabr.core.tensor.lazy.GraphNode;
import tech.kayys.aljabr.core.tensor.lazy.GraphOptimizer;
import tech.kayys.aljabr.core.tensor.lazy.OpType;

/**
 * End-to-end numerical contract for the rank-2 attention graph rewrite.
 *
 * <p>The unfused graph is evaluated directly, while the optimized graph is
 * evaluated after GraphOptimizer rewrites it to the backend ATTENTION op.
 * Both paths use the same CPU backend and deterministic input tensors.</p>
 */
class CpuAttentionGraphFusionEquivalenceTest {

    @Test
    void fusedAttentionMatchesUnfusedMatmulSoftmaxReference() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[] {
                0.7f, -0.3f, 0.2f, 0.9f,
                -0.2f, 0.9f, 0.4f, 0.5f,
                0.4f, 0.5f, -0.8f, 0.1f,
                0.1f, -0.6f, 0.3f, 0.7f
        }, backend, 4, 4);
        Tensor key = TensorFactory.of(new float[] {
                0.2f, 0.8f, -0.4f, 0.1f,
                0.9f, -0.2f, 0.3f, 0.5f,
                -0.7f, -0.6f, 0.6f, -0.1f,
                0.4f, 0.2f, -0.5f, 0.8f
        }, backend, 4, 4);
        Tensor value = TensorFactory.of(new float[] {
                1f, 2f, 3f, 4f,
                -1f, 2f, 0.5f, 3f,
                4f, -2f, 1f, 0f,
                0.25f, 0.5f, -1f, 2f
        }, backend, 4, 4);

        GraphNode unfused = attentionGraph(query, key, value);
        GraphNode fusedSource = attentionGraph(query, key, value);
        GraphNode optimized = GraphOptimizer.optimize(fusedSource);

        try {
            assertEquals(OpType.ATTENTION, optimized.getOp(),
                    "the canonical rank-2 pattern should select the fused backend operation");

            Tensor reference = new GraphExecutor(backend).evaluate(unfused);
            float[] expected = reference.toFloatArray();

            Tensor actual = new GraphExecutor(backend).evaluate(optimized);
            assertArrayEquals(expected, actual.toFloatArray(), 2.0e-5f,
                    "fused attention must match the unfused matmul/softmax computation");
        } finally {
            releaseOperationResults(unfused);
            releaseOperationResults(optimized);
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }

    private static GraphNode attentionGraph(Tensor query, Tensor key, Tensor value) {
        GraphNode queryNode = GraphNode.constant(query);
        GraphNode keyNode = GraphNode.constant(key);
        GraphNode valueNode = GraphNode.constant(value);
        Shape matrix = new Shape(4, 4);

        GraphNode transpose = operation(OpType.TRANSPOSE, List.of(keyNode), new Object[0], matrix);
        GraphNode scores = operation(OpType.MATMUL, List.of(queryNode, transpose), new Object[0], matrix);
        GraphNode scaled = operation(OpType.DIV_SCALAR, List.of(scores),
                new Object[] { 2.0f }, matrix);
        GraphNode probabilities = operation(OpType.SOFTMAX, List.of(scaled), new Object[0], matrix);
        return operation(OpType.MATMUL, List.of(probabilities, valueNode), new Object[0], matrix);
    }

    private static GraphNode operation(OpType op, List<GraphNode> inputs, Object[] args, Shape shape) {
        return new GraphNode(op, inputs, args, shape, DType.F32);
    }

    private static void releaseOperationResults(GraphNode root) {
        Set<GraphNode> visited = Collections.newSetFromMap(new IdentityHashMap<>());
        releaseOperationResults(root, visited);
    }

    private static void releaseOperationResults(GraphNode node, Set<GraphNode> visited) {
        if (!visited.add(node)) {
            return;
        }
        for (GraphNode input : node.getInputs()) {
            releaseOperationResults(input, visited);
        }
        if (node.getOp() != OpType.CONSTANT && node.getMaterializedData() != null) {
            node.getMaterializedData().release();
        }
    }
}
