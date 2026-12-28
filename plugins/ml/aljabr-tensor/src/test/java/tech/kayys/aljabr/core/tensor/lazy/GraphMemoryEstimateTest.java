package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;

class GraphMemoryEstimateTest {

    @Test
    void estimatesPeakLiveBytesForLinearGraphIncludingBorrowedInput() {
        GraphStructureKey key = key(
                node(0, OpType.ADD, List.of(1), 4L, DType.F32),
                node(1, OpType.CONSTANT, List.of(), 4L, DType.F32));
        GraphMemoryEstimate.Result result = analyze(key);

        assertEquals(16L, result.valueFor(0).logicalBytes().orElseThrow());
        assertEquals(GraphValueStorageAnalysis.StorageKind.BORROWED_INPUT,
                result.valueFor(1).storageKind());
        assertEquals(32L, result.peakLiveLogicalBytes().orElseThrow());
        assertEquals(16L, result.totalManagedOutputBytes().orElseThrow());
    }

    @Test
    void accountsForBlockQuantizedStorage() {
        GraphStructureKey key = key(node(0, OpType.CONSTANT, List.of(), 32L, DType.Q8_0));
        assertEquals(34L, analyze(key).valueFor(0).logicalBytes().orElseThrow());
    }

    @Test
    void reportsUnknownForDynamicOrMisalignedQuantizedShapes() {
        GraphStructureKey dynamic = key(node(0, OpType.CONSTANT, List.of(), -1L, DType.F32));
        GraphStructureKey misaligned = key(node(0, OpType.CONSTANT, List.of(), 31L, DType.Q8_0));

        assertTrue(analyze(dynamic).valueFor(0).logicalBytes().isEmpty());
        assertTrue(analyze(misaligned).valueFor(0).logicalBytes().isEmpty());
        assertTrue(analyze(misaligned).peakLiveLogicalBytes().isEmpty());
    }

    @Test
    void reportsUnknownWhenShapeOrAggregateOverflows() {
        GraphStructureKey overflow = key(node(0, OpType.CONSTANT, List.of(),
                Long.MAX_VALUE, DType.F32));
        assertTrue(analyze(overflow).valueFor(0).logicalBytes().isEmpty());

        GraphStructureKey aggregate = key(
                node(0, OpType.ADD, List.of(1, 2), Long.MAX_VALUE / 4, DType.F32),
                node(1, OpType.CONSTANT, List.of(), Long.MAX_VALUE / 4, DType.F32),
                node(2, OpType.CONSTANT, List.of(), Long.MAX_VALUE / 4, DType.F32));
        assertTrue(analyze(aggregate).peakLiveLogicalBytes().isEmpty());
    }

    @Test
    void rejectsMismatchedAnalysisInputs() {
        GraphStructureKey key = key(node(0, OpType.CONSTANT, List.of(), 1L, DType.F32));
        GraphExecutionPlan plan = GraphExecutionPlan.from(key);
        GraphLivenessAnalysis.Result liveness =
                GraphLivenessAnalysis.analyze(key, plan);
        GraphValueStorageAnalysis.Result storage = GraphValueStorageAnalysis.analyze(key);
        GraphStructureKey other = key(
                node(0, OpType.ADD, List.of(1, 1), 2L, DType.F32),
                node(1, OpType.CONSTANT, List.of(), 2L, DType.F32));

        assertThrows(IllegalArgumentException.class,
                () -> GraphMemoryEstimate.analyze(other, plan, liveness, storage));
        // The shape is part of the key, so its plan and analyses must be rebuilt.
        assertEquals(8L, GraphMemoryEstimate.analyze(other, GraphExecutionPlan.from(other),
                GraphLivenessAnalysis.analyze(other, GraphExecutionPlan.from(other)),
                GraphValueStorageAnalysis.analyze(other)).valueFor(0).logicalBytes().orElseThrow());
    }

    private static GraphMemoryEstimate.Result analyze(GraphStructureKey key) {
        GraphExecutionPlan plan = GraphExecutionPlan.from(key);
        return GraphMemoryEstimate.analyze(key, plan,
                GraphLivenessAnalysis.analyze(key, plan),
                GraphValueStorageAnalysis.analyze(key));
    }

    private static GraphStructureKey key(GraphStructureKey.Node... nodes) {
        return new GraphStructureKey(List.of(nodes), 0);
    }

    private static GraphStructureKey.Node node(
            int id, OpType operation, List<Integer> inputs, long elements, DType dtype) {
        return new GraphStructureKey.Node(id, operation, List.of(elements), dtype, inputs, List.of());
    }
}
