package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;

class GraphValueStorageAnalysisTest {

    @Test
    void distinguishesBorrowedLeavesFromExecutorManagedOutputs() {
        GraphStructureKey key = key(
                node(0, OpType.ADD, List.of(1, 2)),
                node(1, OpType.CONSTANT, List.of()),
                node(2, OpType.CONSTANT, List.of()));

        GraphValueStorageAnalysis.Result result = GraphValueStorageAnalysis.analyze(key);

        assertEquals(2, result.borrowedInputCount());
        assertEquals(1, result.executorManagedOutputCount());
        assertEquals(GraphValueStorageAnalysis.StorageKind.EXECUTOR_MANAGED_OUTPUT,
                result.valueFor(0).storageKind());
        assertEquals(GraphValueStorageAnalysis.StorageKind.BORROWED_INPUT,
                result.valueFor(1).storageKind());
        assertFalse(result.valueFor(1).executorManagesHandle());
        assertTrue(result.valueFor(0).executorManagesHandle());
    }

    @Test
    void doesNotAssumeComputedOutputsHaveUniqueBackingStorage() {
        GraphStructureKey key = key(
                node(0, OpType.RESHAPE, List.of(1)),
                node(1, OpType.CONSTANT, List.of()));

        GraphValueStorageAnalysis.ValueStorage output =
                GraphValueStorageAnalysis.analyze(key).valueFor(0);

        assertEquals(GraphValueStorageAnalysis.AliasKnowledge.UNKNOWN,
                output.aliasKnowledge());
        assertFalse(output.aliasingIsKnown());
        assertTrue(GraphValueStorageAnalysis.analyze(key).hasUnknownOutputAliasing());
    }

    @Test
    void supportsGraphsWithOnlyABorrowedLeaf() {
        GraphStructureKey key = key(node(0, OpType.CONSTANT, List.of()));

        GraphValueStorageAnalysis.Result result = GraphValueStorageAnalysis.analyze(key);

        assertEquals(1, result.borrowedInputCount());
        assertEquals(0, result.executorManagedOutputCount());
        assertFalse(result.hasUnknownOutputAliasing());
    }

    @Test
    void returnsImmutableNodeOrderedClassifications() {
        GraphStructureKey key = key(
                node(0, OpType.ADD, List.of(1, 2)),
                node(1, OpType.CONSTANT, List.of()),
                node(2, OpType.CONSTANT, List.of()));

        GraphValueStorageAnalysis.Result result = GraphValueStorageAnalysis.analyze(key);

        assertThrows(UnsupportedOperationException.class,
                () -> result.valuesByNodeId().add(result.valueFor(0)));
        assertEquals(0, result.valueFor(0).nodeId());
        assertEquals(2, result.valueFor(2).nodeId());
    }

    @Test
    void rejectsInvalidGraphStructure() {
        GraphStructureKey key = key(
                node(0, OpType.ADD, List.of(7)),
                node(1, OpType.CONSTANT, List.of()));

        assertThrows(IllegalArgumentException.class,
                () -> GraphValueStorageAnalysis.analyze(key));
    }

    private static GraphStructureKey key(GraphStructureKey.Node... nodes) {
        return new GraphStructureKey(List.of(nodes), 0);
    }

    private static GraphStructureKey.Node node(
            int id, OpType operation, List<Integer> inputIds) {
        return new GraphStructureKey.Node(id, operation, List.of(1L), DType.F32,
                inputIds, List.of());
    }
}
