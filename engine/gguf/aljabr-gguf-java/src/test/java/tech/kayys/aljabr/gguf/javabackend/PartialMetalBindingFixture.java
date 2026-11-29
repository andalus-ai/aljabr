package tech.kayys.aljabr.gguf.javabackend;

import java.lang.foreign.MemorySegment;

/** Minimal public binding fixture representing an older Metal runtime. */
public final class PartialMetalBindingFixture {
    public int ffnGatedFused(
            MemorySegment output,
            MemorySegment input,
            MemorySegment gateWeights,
            MemorySegment upWeights,
            MemorySegment downWeights,
            int dimension,
            int feedForwardDimension,
            int gateType,
            int upType,
            int downType,
            int activationKind
    ) {
        return 0;
    }

    public int matvecTransposedRightQ4K(
            MemorySegment output,
            MemorySegment weights,
            MemorySegment input,
            int rows,
            int columns
    ) {
        return 0;
    }
}
