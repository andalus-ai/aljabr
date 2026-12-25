package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.lazy.GraphValueStorageAnalysis.AliasKnowledge;
import tech.kayys.aljabr.core.tensor.lazy.GraphValueStorageAnalysis.StorageKind;
import tech.kayys.aljabr.core.tensor.lazy.GraphValueStorageAnalysis.ValueStorage;

class GraphStorageAliasGroupsTest {
    @Test
    void resolvesAliasChainsAndKeepsPossibleAliasesUnknown() {
        GraphStructureKey key = new GraphStructureKey(List.of(
                node(0, OpType.ADD, 1, 2),
                node(1, OpType.RESHAPE, 3),
                node(2, OpType.RESHAPE, 4),
                node(3, OpType.RESHAPE, 4),
                node(4, OpType.CONSTANT)), 0);
        var storage = new GraphValueStorageAnalysis.Result(List.of(
                output(0, AliasKnowledge.FRESH_STORAGE, -1),
                output(1, AliasKnowledge.ALIASES_INPUT, 3),
                output(2, AliasKnowledge.MAY_ALIAS_INPUT, 4),
                output(3, AliasKnowledge.ALIASES_INPUT, 4),
                new ValueStorage(4, StorageKind.BORROWED_INPUT, AliasKnowledge.NOT_APPLICABLE, -1)));
        var groups = GraphStorageAliasGroups.analyze(key, GraphExecutionPlan.from(key), storage);
        assertEquals(List.of(0, 4, -1, 4, 4), groups.originsByNodeId());
        assertFalse(groups.isResolved(2));
        assertThrows(UnsupportedOperationException.class, () -> groups.originsByNodeId().add(7));
    }

    @Test
    void exactAliasOfUnknownRemainsUnknown() {
        GraphStructureKey key = new GraphStructureKey(List.of(
                node(0, OpType.RESHAPE, 1), node(1, OpType.ADD, 2),
                node(2, OpType.CONSTANT)), 0);
        var storage = new GraphValueStorageAnalysis.Result(List.of(
                output(0, AliasKnowledge.ALIASES_INPUT, 1),
                output(1, AliasKnowledge.UNKNOWN, -1),
                new ValueStorage(2, StorageKind.BORROWED_INPUT, AliasKnowledge.NOT_APPLICABLE, -1)));
        assertEquals(List.of(-1, -1, 2), GraphStorageAliasGroups.analyze(
                key, GraphExecutionPlan.from(key), storage).originsByNodeId());
    }

    @Test
    void rejectsAliasToNonInput() {
        GraphStructureKey key = new GraphStructureKey(List.of(
                node(0, OpType.RESHAPE, 1), node(1, OpType.CONSTANT)), 0);
        var storage = new GraphValueStorageAnalysis.Result(List.of(
                output(0, AliasKnowledge.ALIASES_INPUT, 0),
                new ValueStorage(1, StorageKind.BORROWED_INPUT, AliasKnowledge.NOT_APPLICABLE, -1)));
        assertThrows(IllegalArgumentException.class, () -> GraphStorageAliasGroups.analyze(
                key, GraphExecutionPlan.from(key), storage));
    }

    private static ValueStorage output(int id, AliasKnowledge knowledge, int input) {
        return new ValueStorage(id, StorageKind.EXECUTOR_MANAGED_OUTPUT, knowledge, input);
    }

    private static GraphStructureKey.Node node(int id, OpType op, Integer... inputs) {
        return new GraphStructureKey.Node(id, op, List.of(1L), DType.F32,
                List.of(inputs), List.of());
    }
}
