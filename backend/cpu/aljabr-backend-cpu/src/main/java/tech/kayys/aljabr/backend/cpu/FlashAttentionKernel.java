package tech.kayys.aljabr.backend.cpu;

import java.lang.foreign.MemorySegment;
import java.util.Objects;

/**
 * Compatibility entry point for the original single-head CPU flash-attention API.
 *
 * <p>Execution is delegated to {@link FlashAttentionCpu}, keeping validation,
 * online-softmax edge-case handling, worker failure propagation, and segment
 * lifetime behavior in one implementation.</p>
 */
public final class FlashAttentionKernel {

    public FlashAttentionKernel() {
    }

    /**
     * Computes unmasked single-head attention over contiguous F32 segments.
     *
     * <p>Each segment must contain at least {@code seqLen * headDim} floats.
     * The segments must remain alive and accessible until this method returns.
     * The compatibility API uses one worker; callers requiring explicit
     * parallelism should use {@link FlashAttentionCpu#forwardSegments}.</p>
     *
     * @throws IllegalArgumentException for invalid dimensions or segment sizes
     * @throws IllegalStateException if execution is interrupted or a worker fails
     */
    public static void forward(
            MemorySegment Q,
            MemorySegment K,
            MemorySegment V,
            MemorySegment O,
            int seqLen,
            int headDim) {
        Objects.requireNonNull(Q, "Q");
        Objects.requireNonNull(K, "K");
        Objects.requireNonNull(V, "V");
        Objects.requireNonNull(O, "O");
        try {
            FlashAttentionCpu.forwardSegments(Q, K, V, O, seqLen, headDim, 1);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(
                    "Interrupted while computing compatibility CPU flash attention", e);
        }
    }
}
