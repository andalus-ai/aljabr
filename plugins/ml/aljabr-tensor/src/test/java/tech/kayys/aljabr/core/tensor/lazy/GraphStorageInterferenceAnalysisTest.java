package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import org.junit.jupiter.api.Test;

class GraphStorageInterferenceAnalysisTest {
    @Test
    void distinguishesOverlappingAndDisjointOwnedGroups() {
        var liveness = new GraphStorageLivenessAnalysis.Result(List.of(
                new GraphStorageLivenessAnalysis.GroupInterval(1, 0, 2, false),
                new GraphStorageLivenessAnalysis.GroupInterval(3, 3, 5, false),
                new GraphStorageLivenessAnalysis.GroupInterval(5, 2, 4, false)),
                List.of(), 6);
        var result = GraphStorageInterferenceAnalysis.analyze(liveness);
        assertTrue(result.complete());
        assertEquals(GraphStorageInterferenceAnalysis.Relation.DISJOINT, result.relationBetween(1, 3));
        assertTrue(result.canShareAllocation(1, 3));
        assertEquals(GraphStorageInterferenceAnalysis.Relation.INTERFERES, result.relationBetween(1, 5));
        assertFalse(result.canShareAllocation(1, 5));
        assertThrows(UnsupportedOperationException.class, () -> result.pairs().clear());
    }

    @Test
    void borrowedAndIncompleteGroupsNeverClaimDisjointness() {
        var borrowed = new GraphStorageLivenessAnalysis.Result(List.of(
                new GraphStorageLivenessAnalysis.GroupInterval(1, 0, 0, true),
                new GraphStorageLivenessAnalysis.GroupInterval(3, 2, 2, false)),
                List.of(), 3);
        var borrowedResult = GraphStorageInterferenceAnalysis.analyze(borrowed);
        assertEquals(GraphStorageInterferenceAnalysis.Relation.UNKNOWN,
                borrowedResult.relationBetween(1, 3));
        assertFalse(borrowedResult.canShareAllocation(1, 3));

        var incomplete = new GraphStorageLivenessAnalysis.Result(List.of(
                new GraphStorageLivenessAnalysis.GroupInterval(1, 0, 0, false),
                new GraphStorageLivenessAnalysis.GroupInterval(3, 2, 2, false)),
                List.of(4), 3);
        var incompleteResult = GraphStorageInterferenceAnalysis.analyze(incomplete);
        assertFalse(incompleteResult.complete());
        assertEquals(GraphStorageInterferenceAnalysis.Relation.UNKNOWN,
                incompleteResult.relationBetween(1, 3));
    }

    @Test
    void inclusiveEndpointsInterfere() {
        var liveness = new GraphStorageLivenessAnalysis.Result(List.of(
                new GraphStorageLivenessAnalysis.GroupInterval(0, 0, 2, false),
                new GraphStorageLivenessAnalysis.GroupInterval(1, 2, 4, false)),
                List.of(), 5);
        assertEquals(GraphStorageInterferenceAnalysis.Relation.INTERFERES,
                GraphStorageInterferenceAnalysis.analyze(liveness).relationBetween(0, 1));
    }
}
