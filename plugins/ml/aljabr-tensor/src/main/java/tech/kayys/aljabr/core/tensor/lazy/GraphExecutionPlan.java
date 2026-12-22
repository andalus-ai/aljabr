package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;

/**
 * Immutable, backend-independent execution order for a graph structure.
 *
 * <p>The plan stores only structural node IDs. It deliberately retains no
 * {@link GraphNode}, {@code Tensor}, backend, or materialized value. A caller
 * binds these IDs to the nodes of a particular graph instance when executing
 * the plan.</p>
 *
 * <p>Node IDs use the deterministic breadth-first numbering in
 * {@link GraphStructureKey}. The order exposed here is dependency-first
 * postorder, suitable for a forward graph walk.</p>
 */
public record GraphExecutionPlan(List<Integer> topologicalOrder) {

    public GraphExecutionPlan {
        topologicalOrder = List.copyOf(topologicalOrder);
        if (topologicalOrder.isEmpty()) {
            throw new IllegalArgumentException("An execution plan must contain at least one node");
        }
        boolean[] seen = new boolean[topologicalOrder.size()];
        for (int nodeId : topologicalOrder) {
            if (nodeId < 0 || nodeId >= seen.length || seen[nodeId]) {
                throw new IllegalArgumentException(
                        "Topological order must contain each contiguous node ID exactly once");
            }
            seen[nodeId] = true;
        }
    }

    /**
     * Compiles a structural key into a dependency-first node-ID order.
     *
     * <p>This is an iterative DFS: graph depth does not consume the Java call
     * stack, and shared dependencies are emitted only once.</p>
     *
     * @throws IllegalArgumentException if the key contains invalid IDs or a cycle
     */
    public static GraphExecutionPlan from(GraphStructureKey key) {
        if (key == null) {
            throw new IllegalArgumentException("Graph structure key must not be null");
        }

        List<GraphStructureKey.Node> nodes = key.nodes();
        int nodeCount = nodes.size();
        for (int id = 0; id < nodeCount; id++) {
            if (nodes.get(id).id() != id) {
                throw new IllegalArgumentException("Graph node IDs must match their list positions");
            }
        }
        byte[] state = new byte[nodeCount];
        List<Integer> order = new ArrayList<>(nodeCount);
        ArrayDeque<Frame> pending = new ArrayDeque<>();
        pending.push(new Frame(key.rootId()));

        while (!pending.isEmpty()) {
            Frame frame = pending.peek();
            int nodeId = frame.nodeId();
            GraphStructureKey.Node node = nodes.get(nodeId);

            if (state[nodeId] == 0) {
                state[nodeId] = 1;
            }

            List<Integer> inputs = node.inputIds();
            if (frame.nextInputIndex() < inputs.size()) {
                int inputId = inputs.get(frame.nextInputIndex());
                frame.advance();
                if (inputId < 0 || inputId >= nodeCount) {
                    throw new IllegalArgumentException("Graph input references unknown node ID " + inputId);
                }
                if (state[inputId] == 1) {
                    throw new IllegalArgumentException("Graph structure contains a cycle at node " + inputId);
                }
                if (state[inputId] == 0) {
                    pending.push(new Frame(inputId));
                }
            } else {
                pending.pop();
                if (state[nodeId] != 2) {
                    state[nodeId] = 2;
                    order.add(nodeId);
                }
            }
        }

        if (order.size() != nodeCount) {
            throw new IllegalArgumentException("Every node in the graph key must be reachable from its root");
        }
        return new GraphExecutionPlan(order);
    }

    private static final class Frame {
        private final int nodeId;
        private int nextInputIndex;

        private Frame(int nodeId) {
            this.nodeId = nodeId;
        }

        private int nodeId() {
            return nodeId;
        }

        private int nextInputIndex() {
            return nextInputIndex;
        }

        private void advance() {
            nextInputIndex++;
        }
    }
}
