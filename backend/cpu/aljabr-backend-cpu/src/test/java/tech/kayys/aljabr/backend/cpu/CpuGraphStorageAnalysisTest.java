package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.lazy.GraphBufferReuseAnalysis;
import tech.kayys.aljabr.core.tensor.lazy.GraphExecutionPlan;
import tech.kayys.aljabr.core.tensor.lazy.GraphLivenessAnalysis;
import tech.kayys.aljabr.core.tensor.lazy.GraphStructureKey;
import tech.kayys.aljabr.core.tensor.lazy.GraphValueStorageAnalysis;
import tech.kayys.aljabr.core.tensor.lazy.OpType;

class CpuGraphStorageAnalysisTest {

    @Test
    void resolvesCpuViewContractToTheActualGraphInputNode() {
        GraphStructureKey key = new GraphStructureKey(List.of(
                node(0, OpType.TRANSPOSE, List.of(1)),
                node(1, OpType.CONSTANT, List.of())), 0);

        GraphValueStorageAnalysis.ValueStorage output =
                GraphValueStorageAnalysis.analyze(key, new CpuBackend()).valueFor(0);

        assertEquals(GraphValueStorageAnalysis.AliasKnowledge.ALIASES_INPUT,
                output.aliasKnowledge());
        assertEquals(1, output.aliasInputNodeId());
        assertFalse(output.aliasingIsKnown());
    }

    @Test
    void blocksReuseBetweenDisjointViewsOfBorrowedInputs() {
        GraphStructureKey key = new GraphStructureKey(List.of(
                node(0, OpType.ADD, List.of(2, 4)),
                node(1, OpType.TRANSPOSE, List.of(3)),
                node(2, OpType.SILU, List.of(1)),
                node(3, OpType.CONSTANT, List.of()),
                node(4, OpType.TRANSPOSE, List.of(5)),
                node(5, OpType.CONSTANT, List.of())), 0);
        GraphExecutionPlan plan = GraphExecutionPlan.from(key);
        GraphValueStorageAnalysis.Result storage =
                GraphValueStorageAnalysis.analyze(key, new CpuBackend());
        GraphBufferReuseAnalysis.Result reuse = GraphBufferReuseAnalysis.analyze(
                key, plan, GraphLivenessAnalysis.analyze(key, plan), storage);

        assertEquals(GraphBufferReuseAnalysis.Decision.BLOCKED_ALIASING,
                reuse.assess(1, 4).decision());
    }

    @Test
    void keepsBackendUnknownOperationsConservative() {
        GraphStructureKey key = new GraphStructureKey(List.of(
                node(0, OpType.ADD, List.of(1, 2)),
                node(1, OpType.CONSTANT, List.of()),
                node(2, OpType.CONSTANT, List.of())), 0);

        GraphValueStorageAnalysis.ValueStorage output =
                GraphValueStorageAnalysis.analyze(key, new CpuBackend()).valueFor(0);

        assertEquals(GraphValueStorageAnalysis.AliasKnowledge.UNKNOWN,
                output.aliasKnowledge());
        assertEquals(-1, output.aliasInputNodeId());
    }

    @Test
    void distinguishesPossibleAliasesFromGuaranteedUniqueStorage() {
        GraphStructureKey reshapeKey = new GraphStructureKey(List.of(
                node(0, OpType.RESHAPE, List.of(1)),
                node(1, OpType.CONSTANT, List.of())), 0);
        GraphValueStorageAnalysis.ValueStorage possibleAlias =
                GraphValueStorageAnalysis.analyze(reshapeKey, new CpuBackend()).valueFor(0);
        assertEquals(GraphValueStorageAnalysis.AliasKnowledge.MAY_ALIAS_INPUT,
                possibleAlias.aliasKnowledge());
        assertFalse(possibleAlias.aliasingIsKnown());

        GraphStructureKey addKey = new GraphStructureKey(List.of(
                node(0, OpType.ADD, List.of(1, 2)),
                node(1, OpType.CONSTANT, List.of()),
                node(2, OpType.CONSTANT, List.of())), 0);
        GraphValueStorageAnalysis.ValueStorage unique =
                GraphValueStorageAnalysis.analyze(addKey, new CpuBackend()).valueFor(0);
        assertEquals(GraphValueStorageAnalysis.AliasKnowledge.UNIQUE_STORAGE,
                unique.aliasKnowledge());
        assertTrue(unique.aliasingIsKnown());
    }

    private static GraphStructureKey.Node node(
            int id, OpType operation, List<Integer> inputs) {
        return new GraphStructureKey.Node(id, operation, List.of(1L), DType.F32,
                inputs, List.of());
    }
}
