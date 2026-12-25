package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.lazy.GraphValueStorageAnalysis.AliasKnowledge;
import tech.kayys.aljabr.core.tensor.lazy.GraphValueStorageAnalysis.StorageKind;
import tech.kayys.aljabr.core.tensor.lazy.GraphValueStorageAnalysis.ValueStorage;

class GraphStorageLivenessAnalysisTest {
    @Test
    void extendsOriginThroughAliasChainAndKeepsOutputLive() {
        var key = new GraphStructureKey(List.of(
                node(0, OpType.ADD, 1, 2),
                node(1, OpType.RESHAPE, 3),
                node(2, OpType.CONSTANT),
                node(3, OpType.RESHAPE, 4),
                node(4, OpType.ADD, 5, 6),
                node(5, OpType.CONSTANT),
                node(6, OpType.CONSTANT)), 0);
        var storage = new GraphValueStorageAnalysis.Result(List.of(
                output(0, AliasKnowledge.FRESH_STORAGE, -1),
                output(1, AliasKnowledge.ALIASES_INPUT, 3),
                borrowed(2),
                output(3, AliasKnowledge.ALIASES_INPUT, 4),
                output(4, AliasKnowledge.FRESH_STORAGE, -1),
                borrowed(5), borrowed(6)));
        var plan = GraphExecutionPlan.from(key);
        var values = GraphLivenessAnalysis.analyze(key, plan);
        var result = GraphStorageLivenessAnalysis.analyze(key, plan, storage);
        var origin = result.groups().stream().filter(g -> g.originNodeId() == 4).findFirst().orElseThrow();
        assertTrue(result.complete());
        assertFalse(origin.borrowed());
        assertEquals(values.intervalFor(4).startStep(), origin.startStep());
        assertEquals(values.intervalFor(1).endStep(), origin.endStep());
        assertTrue(origin.endStep() > values.intervalFor(4).endStep());
        var root = result.groups().stream().filter(g -> g.originNodeId() == 0).findFirst().orElseThrow();
        assertEquals(result.executionStepCount() - 1, root.endStep());
        assertTrue(result.groups().stream().anyMatch(g -> g.originNodeId() == 2 && g.borrowed()));
    }

    @Test
    void unresolvedAliasesMakeAnalysisIncomplete() {
        var key = new GraphStructureKey(List.of(
                node(0, OpType.RESHAPE, 1), node(1, OpType.RESHAPE, 2),
                node(2, OpType.CONSTANT)), 0);
        var storage = new GraphValueStorageAnalysis.Result(List.of(
                output(0, AliasKnowledge.ALIASES_INPUT, 1),
                output(1, AliasKnowledge.MAY_ALIAS_INPUT, 2), borrowed(2)));
        var result = GraphStorageLivenessAnalysis.analyze(key, GraphExecutionPlan.from(key), storage);
        assertFalse(result.complete());
        assertEquals(List.of(0, 1), result.unresolvedNodeIds());
        assertThrows(UnsupportedOperationException.class, () -> result.groups().clear());
    }

    private static ValueStorage output(int id, AliasKnowledge knowledge, int input) {
        return new ValueStorage(id, StorageKind.EXECUTOR_MANAGED_OUTPUT, knowledge, input);
    }

    private static ValueStorage borrowed(int id) {
        return new ValueStorage(id, StorageKind.BORROWED_INPUT, AliasKnowledge.NOT_APPLICABLE, -1);
    }

    private static GraphStructureKey.Node node(int id, OpType op, Integer... inputs) {
        return new GraphStructureKey.Node(id, op, List.of(1L), DType.F32,
                List.of(inputs), List.of());
    }
}
