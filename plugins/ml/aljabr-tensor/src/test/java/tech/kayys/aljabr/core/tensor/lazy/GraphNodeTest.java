package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.Shape;
import tech.kayys.aljabr.core.tensor.Tensor;

class GraphNodeTest {

    @Test
    void snapshotsArrayArgumentsAtConstruction() {
        long[] dimensions = { 2, 3, 4 };
        GraphNode node = new GraphNode(
                OpType.RESHAPE, List.of(), new Object[] { dimensions }, new Shape(2, 3, 4), DType.F32);

        dimensions[0] = 99L;

        assertArrayEquals(new long[] { 2, 3, 4 }, (long[]) node.getArgs()[0]);
    }

    @Test
    void returnsIndependentCopiesOfArrayArguments() {
        GraphNode node = new GraphNode(
                OpType.RESHAPE, List.of(), new Object[] { new long[] { 2, 3 } }, new Shape(2, 3), DType.F32);

        long[] firstRead = (long[]) node.getArgs()[0];
        firstRead[0] = 99L;

        assertArrayEquals(new long[] { 2, 3 }, (long[]) node.getArgs()[0]);
    }

    @Test
    void recursivelySnapshotsNestedArrayArguments() {
        long[][] slices = { { 1, 2 }, { 3, 4 } };
        GraphNode node = new GraphNode(
                OpType.SLICE, List.of(), new Object[] { slices }, new Shape(2, 2), DType.F32);

        slices[0][0] = 99L;
        long[][] firstRead = (long[][]) node.getArgs()[0];
        firstRead[1][1] = 88L;

        assertArrayEquals(new long[] { 1, 2 }, ((long[][]) node.getArgs()[0])[0]);
        assertArrayEquals(new long[] { 3, 4 }, ((long[][]) node.getArgs()[0])[1]);
    }

    @Test
    void preservesCompatibilityConstructorWithoutBackwardFunction() {
        GraphNode node = new GraphNode(OpType.ADD, List.of(), new Object[0], new Shape(1), DType.F32);

        assertFalse(node.hasBackwardFunction());
        assertNull(node.getBackwardFunction());
    }

    @Test
    void exposesOperationSpecificBackwardFunction() {
        var backward = (tech.kayys.aljabr.core.tensor.autograd.BackwardFunction)
                (output, outputGradient, inputs, arguments) -> new Tensor[] { null, null };
        GraphNode node = new GraphNode(OpType.ADD, List.of(), new Object[0], new Shape(1), DType.F32, backward);

        assertTrue(node.hasBackwardFunction());
        assertSame(backward, node.getBackwardFunction());
    }
    @Test
    void storesWinningIndexOnlyOnMaxNodes() {
        GraphNode node = new GraphNode(OpType.MAX, List.of(), new Object[0], new Shape(1), DType.F32);

        assertNull(node.getMaxReductionIndex());
        node.setMaxReductionIndex(4L);
        assertEquals(4L, node.getMaxReductionIndex());
        assertThrows(IllegalStateException.class, () -> node.setMaxReductionIndex(5L));
    }

    @Test
    void rejectsWinningIndexMetadataOnOtherOperations() {
        GraphNode node = new GraphNode(OpType.ADD, List.of(), new Object[0], new Shape(1), DType.F32);

        assertThrows(IllegalStateException.class, () -> node.setMaxReductionIndex(0L));
    }

    @Test
    void requiresGradTraversalHandlesDeepGraphsWithoutRecursion() {
        Shape shape = new Shape(1);
        GraphNode node = new GraphNode(OpType.ADD, List.of(), new Object[0], shape, DType.F32);

        for (int i = 0; i < 20_000; i++) {
            node = new GraphNode(OpType.ADD, List.of(node, node), new Object[0], shape, DType.F32);
        }

        assertFalse(node.requiresGrad());
    }

    @Test
    void requiresGradTraversalVisitsSharedSubgraphsOnlyOnce() {
        Shape shape = new Shape(1);
        GraphNode node = new GraphNode(OpType.ADD, List.of(), new Object[0], shape, DType.F32);

        // A recursive walk expands this compact DAG into an exponential tree.
        for (int i = 0; i < 48; i++) {
            node = new GraphNode(OpType.ADD, List.of(node, node), new Object[0], shape, DType.F32);
        }

        assertFalse(node.requiresGrad());
    }

    @Test
    void rejectsNegativeWinningIndex() {
        GraphNode node = new GraphNode(OpType.MAX, List.of(), new Object[0], new Shape(1), DType.F32);

        assertThrows(IllegalArgumentException.class, () -> node.setMaxReductionIndex(-1L));
    }

}
