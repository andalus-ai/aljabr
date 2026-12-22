package tech.kayys.aljabr.core.tensor.lazy;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;

class GraphExecutionPlanCacheTest {

    @Test
    void reusesPlansForEqualStructuralKeys() {
        GraphExecutionPlanCache cache = new GraphExecutionPlanCache(2);
        GraphStructureKey first = key();
        GraphStructureKey equivalent = key();

        GraphExecutionPlan compiled = cache.getOrCompile(first);

        assertSame(compiled, cache.getOrCompile(equivalent));
        assertEquals(1, cache.size());
    }

    @Test
    void evictsLeastRecentlyUsedPlanAtCapacity() {
        GraphExecutionPlanCache cache = new GraphExecutionPlanCache(2);
        GraphStructureKey first = key();
        GraphStructureKey second = keyWithArgument(2);
        GraphStructureKey third = keyWithArgument(3);

        GraphExecutionPlan firstPlan = cache.getOrCompile(first);
        GraphExecutionPlan secondPlan = cache.getOrCompile(second);
        assertSame(firstPlan, cache.getOrCompile(key()), "a cache hit refreshes recency");
        cache.getOrCompile(third);

        assertEquals(2, cache.size());
        GraphExecutionPlan recompiled = cache.getOrCompile(second);
        assertNotSame(secondPlan, recompiled,
                "the evicted key is recompiled rather than retained");
        assertSame(recompiled, cache.getOrCompile(second));
        assertEquals(2, cache.size());
    }

    @Test
    void zeroCapacityDisablesCaching() {
        GraphExecutionPlanCache cache = new GraphExecutionPlanCache(0);
        GraphStructureKey key = key();

        assertNotSame(cache.getOrCompile(key), cache.getOrCompile(key));
        assertEquals(0, cache.size());
    }

    @Test
    void rejectsNegativeCapacity() {
        assertThrows(IllegalArgumentException.class, () -> new GraphExecutionPlanCache(-1));
    }

    private static GraphStructureKey key() {
        return keyWithArgument(1);
    }

    private static GraphStructureKey keyWithArgument(int argument) {
        GraphStructureKey.Node root = new GraphStructureKey.Node(
                0, OpType.ADD_SCALAR, List.of(1L), DType.F32,
                List.of(1), List.of(new GraphStructureKey.Argument("int", argument)));
        GraphStructureKey.Node leaf = new GraphStructureKey.Node(
                1, OpType.CONSTANT, List.of(1L), DType.F32, List.of(), List.of());
        return new GraphStructureKey(List.of(root, leaf), 0);
    }
}
