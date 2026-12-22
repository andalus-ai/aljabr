package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.Shape;

class GraphStructureKeyTest {

    @Test
    void equivalentGraphsProduceEqualKeys() {
        GraphNode left = graph(2.0f);
        GraphNode right = graph(2.0f);

        assertEquals(GraphStructureKey.from(left), GraphStructureKey.from(right));
    }

    @Test
    void operationArgumentsShapeAndDtypeAffectTheKey() {
        assertNotEquals(GraphStructureKey.from(graph(2.0f)), GraphStructureKey.from(graph(3.0f)));

        GraphNode differentShape = new GraphNode(
                OpType.ADD_SCALAR,
                List.of(new GraphNode(OpType.CONSTANT, List.of(), new Object[0],
                        new Shape(3), DType.F32)),
                new Object[] { 2.0f }, new Shape(3), DType.F32);
        assertNotEquals(GraphStructureKey.from(graph(2.0f)), GraphStructureKey.from(differentShape));
    }

    @Test
    void preservesSharedSubgraphIdentityInTheKey() {
        GraphNode leaf = constant();
        GraphNode shared = new GraphNode(OpType.ADD, List.of(leaf, leaf),
                new Object[0], new Shape(1), DType.F32);

        GraphNode first = constant(1);
        GraphNode second = constant(1);
        GraphNode duplicated = new GraphNode(OpType.ADD, List.of(first, second),
                new Object[0], new Shape(1), DType.F32);

        assertNotEquals(GraphStructureKey.from(shared), GraphStructureKey.from(duplicated));
    }

    @Test
    void treatsConstantLeavesAsShapeAndDtypeOnly() {
        GraphNode first = constant(1);
        GraphNode second = constant();

        assertEquals(GraphStructureKey.from(first), GraphStructureKey.from(second));
    }

    @Test
    void snapshotsNestedArrayArgumentsIntoTheKey() {
        long[] dimensions = { 2, 3 };
        GraphNode first = new GraphNode(OpType.RESHAPE, List.of(constant(1)),
                new Object[] { dimensions }, new Shape(2, 3), DType.F32);
        GraphStructureKey key = GraphStructureKey.from(first).orElseThrow();

        dimensions[0] = 99;
        assertEquals(key, GraphStructureKey.from(first).orElseThrow());
    }

    @Test
    void declinesArgumentsWithoutStableValueSemantics() {
        Object mutable = new Object();
        GraphNode node = new GraphNode(OpType.ADD_SCALAR, List.of(constant(1)),
                new Object[] { mutable }, new Shape(1), DType.F32);

        assertTrue(GraphStructureKey.from(node).isEmpty());
    }

    @Test
    void publicArgumentValuesCannotRetainMutableObjects() {
        List<GraphStructureKey.Argument> source = new java.util.ArrayList<>();
        source.add(new GraphStructureKey.Argument("java.lang.Integer", 7));
        GraphStructureKey.Argument argument = new GraphStructureKey.Argument("array", source);
        source.clear();

        assertEquals(1, ((List<?>) argument.value()).size());
        assertThrows(IllegalArgumentException.class,
                () -> new GraphStructureKey.Argument("mutable", new Object()));
    }

    @Test
    void handlesDeepGraphsIteratively() {
        GraphNode node = constant(1);
        for (int index = 0; index < 20_000; index++) {
            node = new GraphNode(OpType.ADD, List.of(node, node),
                    new Object[0], new Shape(1), DType.F32);
        }

        GraphStructureKey key = GraphStructureKey.from(node).orElseThrow();
        assertEquals(20_001, key.nodes().size());
    }

    private static GraphNode graph(float scale) {
        GraphNode input = constant(1);
        return new GraphNode(OpType.ADD_SCALAR, List.of(input),
                new Object[] { scale }, new Shape(1), DType.F32);
    }

    private static GraphNode constant() {
        return new GraphNode(OpType.CONSTANT, List.of(), new Object[0],
                new Shape(1), DType.F32);
    }
}
