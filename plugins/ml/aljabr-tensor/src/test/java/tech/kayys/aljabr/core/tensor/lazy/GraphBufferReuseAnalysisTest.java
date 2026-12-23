package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;

class GraphBufferReuseAnalysisTest {

    @Test
    void doesNotAuthorizeReuseForBorrowedInputs() {
        GraphStructureKey key = key(
                node(0, OpType.ADD, List.of(1, 2)),
                node(1, OpType.CONSTANT, List.of()),
                node(2, OpType.CONSTANT, List.of()));
        GraphBufferReuseAnalysis.Result result = analyze(key);

        assertEquals(GraphBufferReuseAnalysis.Decision.BLOCKED_BORROWED_INPUT,
                result.assess(1, 2).decision());
        assertFalse(result.assess(1, 2).eligible());
    }

    @Test
    void reportsOverlappingManagedOutputsBeforeConsideringAliasing() {
        GraphStructureKey key = key(
                node(0, OpType.ADD, List.of(1, 2)),
                node(1, OpType.RELU, List.of(3)),
                node(2, OpType.SIGMOID, List.of(3)),
                node(3, OpType.CONSTANT, List.of()));
        GraphBufferReuseAnalysis.Result result = analyze(key);

        assertEquals(GraphBufferReuseAnalysis.Decision.BLOCKED_OVERLAPPING_LIFETIMES,
                result.assess(1, 2).decision());
    }

    @Test
    void reportsUnknownAliasingForNonOverlappingManagedOutputs() {
        // Dependency-first order: 3, 1, 2, 5, 4, 0. The managed
        // intermediate values 1 and 4 have disjoint inclusive lifetimes.
        GraphStructureKey key = key(
                node(0, OpType.ADD, List.of(2, 4)),
                node(1, OpType.RELU, List.of(3)),
                node(2, OpType.SILU, List.of(1)),
                node(3, OpType.CONSTANT, List.of()),
                node(4, OpType.SIGMOID, List.of(5)),
                node(5, OpType.CONSTANT, List.of()));
        GraphBufferReuseAnalysis.Result result = analyze(key);

        assertEquals(GraphBufferReuseAnalysis.Decision.BLOCKED_UNKNOWN_ALIASING,
                result.assess(1, 4).decision());
        assertEquals(4, result.outputsWithUnknownAliasing());
        assertEquals(4, result.outputsWithoutFreshStorageGuarantee());
    }

    @Test
    void blocksPotentiallyAliasingViewsEvenWhenLifetimesAreDisjoint() {
        GraphStructureKey key = key(
                node(0, OpType.ADD, List.of(2, 4)),
                node(1, OpType.RESHAPE, List.of(3)),
                node(2, OpType.SILU, List.of(1)),
                node(3, OpType.CONSTANT, List.of()),
                node(4, OpType.CONTIGUOUS, List.of(5)),
                node(5, OpType.CONSTANT, List.of()));
        GraphBufferReuseAnalysis.Result result = analyze(key);

        assertEquals(GraphBufferReuseAnalysis.Decision.BLOCKED_POTENTIAL_ALIASING,
                result.assess(1, 4).decision());
        assertEquals(1, result.outputsWithUnknownAliasing());
        assertEquals(3, result.outputsWithoutFreshStorageGuarantee());
    }

    @Test
    void permitsOnlyDisjointOutputsWithFreshStorageGuarantees() {
        GraphStructureKey key = key(
                node(0, OpType.ADD, List.of(2, 4)),
                node(1, OpType.CONTIGUOUS, List.of(3)),
                node(2, OpType.SILU, List.of(1)),
                node(3, OpType.CONSTANT, List.of()),
                node(4, OpType.CONTIGUOUS, List.of(5)),
                node(5, OpType.CONSTANT, List.of()));
        GraphBufferReuseAnalysis.Result result = analyze(key);

        assertTrue(result.assess(1, 4).eligible());
        assertEquals(GraphBufferReuseAnalysis.Decision.ELIGIBLE,
                result.assess(1, 4).decision());
    }

    @Test
    void rejectsInvalidPairsAndKeepsValuesImmutable() {
        GraphBufferReuseAnalysis.Result result =
                analyze(key(node(0, OpType.CONSTANT, List.of())));

        assertThrows(IllegalArgumentException.class, () -> result.assess(0, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> result.assess(0, 1));
        assertThrows(UnsupportedOperationException.class,
                () -> result.valuesByNodeId().clear());
    }

    @Test
    void rejectsMismatchedGraphAnalyses() {
        GraphStructureKey first = key(node(0, OpType.CONSTANT, List.of()));
        GraphStructureKey other = key(node(0, OpType.RELU, List.of(1)),
                node(1, OpType.CONSTANT, List.of()));
        GraphExecutionPlan plan = GraphExecutionPlan.from(first);

        assertThrows(IllegalArgumentException.class, () ->
                GraphBufferReuseAnalysis.analyze(other, plan,
                        GraphLivenessAnalysis.analyze(first, plan),
                        GraphValueStorageAnalysis.analyze(first)));
    }

    private static GraphBufferReuseAnalysis.Result analyze(GraphStructureKey key) {
        GraphExecutionPlan plan = GraphExecutionPlan.from(key);
        return GraphBufferReuseAnalysis.analyze(key, plan,
                GraphLivenessAnalysis.analyze(key, plan),
                GraphValueStorageAnalysis.analyze(key));
    }

    private static GraphStructureKey key(GraphStructureKey.Node... nodes) {
        return new GraphStructureKey(List.of(nodes), 0);
    }

    private static GraphStructureKey.Node node(
            int id, OpType operation, List<Integer> inputs) {
        return new GraphStructureKey.Node(id, operation, List.of(1L), DType.F32,
                inputs, List.of());
    }
}
