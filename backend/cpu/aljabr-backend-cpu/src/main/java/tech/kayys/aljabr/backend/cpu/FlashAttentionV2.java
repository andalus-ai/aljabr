package tech.kayys.aljabr.backend.cpu;

import java.lang.foreign.MemorySegment;

/**
 * Compatibility entry point delegating to the canonical CPU attention kernel.
 */
public final class FlashAttentionV2 {
    private FlashAttentionV2() {}

    public static void forward(
            MemorySegment Q, MemorySegment K, MemorySegment V, MemorySegment O,
            int seqLen, int dim, int numThreads) throws InterruptedException {
        FlashAttentionCpu.forwardSegments(Q, K, V, O, seqLen, dim, numThreads);
    }

    /**
     * Multi-head forward pass over layout [B, H, T, D].
     * @throws UnsupportedOperationException multi-head FFM execution is not implemented
     */
    public static void forwardMultiHead(
            MemorySegment Q, MemorySegment K, MemorySegment V, MemorySegment O,
            int batch, int heads, int seqLen, int dim) {
        throw new UnsupportedOperationException(
                "forwardMultiHead: multi-head FFM kernel not yet implemented");
    }
}
