package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;

class GraphLivenessAnalysisTest {

    @Test
    void computesLastUseForALinearChain() {
        GraphStructureKey key = key(
                node(0, List.of(1)),
                node(1, List.of(2)),
                node(2, List.of()));

        GraphLivenessAnalysis.Result result =
                GraphLivenessAnalysis.analyze(key, GraphExecutionPlan.from(key));

        assertEquals(new GraphLivenessAnalysis.LiveInterval(0, 2, 2, true),
                result.intervalFor(0));
        assertEquals(new GraphLivenessAnalysis.LiveInterval(1, 1, 2, false),
                result.intervalFor(1));
        assertEquals(new GraphLivenessAnalysis.LiveInterval(2, 0, 1, false),
                result.intervalFor(2));
        assertEquals(3, result.executionStepCount());
    }

    @Test
    void sharedDependencyRemainsLiveThroughItsLastConsumer() {
        GraphStructureKey key = key(
                node(0, List.of(1, 2)),
                node(1, List.of(3)),
                node(2, List.of(3)),
                node(3, List.of()));

        GraphLivenessAnalysis.Result result =
                GraphLivenessAnalysis.analyze(key, GraphExecutionPlan.from(key));

        assertEquals(new GraphLivenessAnalysis.LiveInterval(3, 0, 2, false),
                result.intervalFor(3));
        assertEquals(2, result.intervalFor(3).endStep());
        assertEquals(3, result.intervalFor(1).endStep());
        assertEquals(3, result.intervalFor(2).endStep());
    }

    @Test
    void keepsRootValueLiveAsGraphOutput() {
        GraphStructureKey key = key(
                node(0, List.of(1)),
                node(1, List.of()));

        GraphLivenessAnalysis.LiveInterval root =
                GraphLivenessAnalysis.analyze(key, GraphExecutionPlan.from(key))
                        .intervalFor(0);

        assertTrue(root.graphOutput());
        assertEquals(root.startStep(), root.endStep());
        assertFalse(GraphLivenessAnalysis.analyze(key, GraphExecutionPlan.from(key))
                .intervalFor(1).graphOutput());
    }

    @Test
    void countsPeakLogicalValuesWithInclusiveEndpoints() {
        GraphStructureKey chain = key(
                node(0, List.of(1)),
                node(1, List.of(2)),
                node(2, List.of()));
        GraphLivenessAnalysis.Result result =
                GraphLivenessAnalysis.analyze(chain, GraphExecutionPlan.from(chain));

        // A consumer's output overlaps its input at the consumer step.
        assertEquals(2, result.peakLiveValueCount());
    }

    @Test
    void countsSharedValuesOnlyOnceAtThePeak() {
        GraphStructureKey diamond = key(
                node(0, List.of(1, 2)),
                node(1, List.of(3)),
                node(2, List.of(3)),
                node(3, List.of()));
        GraphLivenessAnalysis.Result result =
                GraphLivenessAnalysis.analyze(diamond, GraphExecutionPlan.from(diamond));

        assertEquals(3, result.peakLiveValueCount());
    }

    @Test
    void singleNodeGraphHasOneLiveValue() {
        GraphStructureKey single = key(node(0, List.of()));
        assertEquals(1, GraphLivenessAnalysis.analyze(single, GraphExecutionPlan.from(single))
                .peakLiveValueCount());
    }

    @Test
    void resultAndIntervalsAreImmutable() {
        GraphStructureKey key = key(node(0, List.of()));
        GraphLivenessAnalysis.Result result =
                GraphLivenessAnalysis.analyze(key, GraphExecutionPlan.from(key));
        List<GraphLivenessAnalysis.LiveInterval> copy =
                new ArrayList<>(result.intervalsByNodeId());

        copy.clear();
        assertEquals(1, result.intervalsByNodeId().size());
        assertThrows(UnsupportedOperationException.class,
                () -> result.intervalsByNodeId().add(
                        new GraphLivenessAnalysis.LiveInterval(1, 0, 0, false)));
    }

    @Test
    void rejectsAPlanThatDoesNotMatchTheGraphKey() {
        GraphStructureKey key = key(
                node(0, List.of(1)),
                node(1, List.of(2)),
                node(2, List.of()));
        GraphExecutionPlan differentOrder = new GraphExecutionPlan(List.of(1, 2, 0));

        assertThrows(IllegalArgumentException.class,
                () -> GraphLivenessAnalysis.analyze(key, differentOrder));
    }

    private static GraphStructureKey key(GraphStructureKey.Node... nodes) {
        return new GraphStructureKey(List.of(nodes), 0);
    }

    private static GraphStructureKey.Node node(int id, List<Integer> inputs) {
        return new GraphStructureKey.Node(id, OpType.ADD, List.of(1L), DType.F32,
                inputs, List.of());
    }
}
