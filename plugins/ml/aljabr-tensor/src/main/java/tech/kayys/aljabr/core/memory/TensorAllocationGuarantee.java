package tech.kayys.aljabr.core.memory;

/**
 * Guarantee made by a {@link TensorAllocator} about concurrently live
 * allocations.
 */
public enum TensorAllocationGuarantee {
    /**
     * Each successful allocation has backing storage disjoint from every
     * input and every other allocation whose ownership has not been fully
     * released.
     */
    DISTINCT_LIVE_ALLOCATIONS,

    /** No disjoint-storage guarantee is available to graph planning. */
    UNKNOWN
}
