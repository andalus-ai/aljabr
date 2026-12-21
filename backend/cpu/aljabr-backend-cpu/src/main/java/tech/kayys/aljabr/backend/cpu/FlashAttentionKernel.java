package tech.kayys.aljabr.backend.cpu;

import java.lang.foreign.MemorySegment;

/**
 * Compatibility entry point for the original rank-2 CPU attention API.
 *
 * <p>Execution and numerical edge-case semantics are owned by
 * {@link FlashAttentionCpu}; this class remains only to preserve callers of
 * the legacy signature.</p>
 */
public final class FlashAttentionKernel {

    /** Public no-argument constructor retained for source compatibility. */
    public FlashAttentionKernel() {
    }

    /**
     * Executes unmasked contiguous F32 attention using the canonical CPU path.
     * The supplied segments must remain alive until this method returns.
     */
    public static void forward(
            MemorySegment Q,
            MemorySegment K,
            MemorySegment V,
            MemorySegment O,
            int seqLen,
            int headDim) {
        try {
            FlashAttentionCpu.forwardSegments(Q, K, V, O, seqLen, headDim, 1);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while computing CPU flash attention", e);
        }
    }
}
