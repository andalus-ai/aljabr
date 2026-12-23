package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;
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
        assertTrue(output.aliasingIsKnown());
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

    private static GraphStructureKey.Node node(
            int id, OpType operation, List<Integer> inputs) {
        return new GraphStructureKey.Node(id, operation, List.of(1L), DType.F32,
                inputs, List.of());
    }
}
