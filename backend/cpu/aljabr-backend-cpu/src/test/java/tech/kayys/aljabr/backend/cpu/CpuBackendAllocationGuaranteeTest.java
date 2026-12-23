package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.memory.ArenaTensorAllocator;
import tech.kayys.aljabr.core.memory.TensorAllocationGuarantee;
import tech.kayys.aljabr.core.memory.TensorAllocator;

class CpuBackendAllocationGuaranteeTest {

    @Test
    void defaultUnpooledAllocatorGuaranteesDistinctLiveAllocations() {
        CpuBackend backend = new CpuBackend();
        try {
            assertEquals(TensorAllocationGuarantee.DISTINCT_LIVE_ALLOCATIONS,
                    backend.outputAllocationGuarantee());
        } finally {
            backend.close();
        }
    }

    @Test
    void injectedAllocatorMustExplicitlyDeclareItsGuarantee() {
        TensorAllocator legacyAllocator = size -> ArenaTensorAllocator.INSTANCE.allocate(size);
        CpuBackend backend = new CpuBackend(
                null, CpuBackend.PoolOwnership.BORROWED, legacyAllocator);
        try {
            assertEquals(TensorAllocationGuarantee.UNKNOWN,
                    backend.outputAllocationGuarantee());
        } finally {
            backend.close();
        }
    }

    @Test
    void propagatesExplicitAllocatorGuarantee() {
        CpuBackend backend = new CpuBackend(
                null, CpuBackend.PoolOwnership.BORROWED, ArenaTensorAllocator.INSTANCE);
        try {
            assertEquals(TensorAllocationGuarantee.DISTINCT_LIVE_ALLOCATIONS,
                    backend.outputAllocationGuarantee());
        } finally {
            backend.close();
        }
    }
}
