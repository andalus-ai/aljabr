package tech.kayys.aljabr.core.tensor.lazy;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Bounded, executor-local LRU cache for immutable graph execution plans.
 *
 * <p>The cache owns only structural keys and plans. It never retains graph
 * nodes, tensors, backends, or materialized values. A capacity of zero disables
 * caching. All map operations are synchronized; this protects the cache itself,
 * not concurrent execution or mutation of a shared graph.</p>
 */
final class GraphExecutionPlanCache {

    static final int DEFAULT_CAPACITY = 128;

    private final int capacity;
    private final Map<GraphStructureKey, GraphExecutionPlan> plans;

    GraphExecutionPlanCache(int capacity) {
        if (capacity < 0) {
            throw new IllegalArgumentException("Plan cache capacity must not be negative");
        }
        this.capacity = capacity;
        this.plans = new LinkedHashMap<>(16, 0.75f, true);
    }

    synchronized GraphExecutionPlan getOrCompile(GraphStructureKey key) {
        if (key == null) {
            throw new IllegalArgumentException("Graph structure key must not be null");
        }
        GraphExecutionPlan cached = plans.get(key);
        if (cached != null) {
            return cached;
        }

        GraphExecutionPlan compiled = GraphExecutionPlan.from(key);
        if (capacity == 0) {
            return compiled;
        }
        plans.put(key, compiled);
        if (plans.size() > capacity) {
            GraphStructureKey eldest = plans.keySet().iterator().next();
            plans.remove(eldest);
        }
        return compiled;
    }

    synchronized int size() {
        return plans.size();
    }
}
