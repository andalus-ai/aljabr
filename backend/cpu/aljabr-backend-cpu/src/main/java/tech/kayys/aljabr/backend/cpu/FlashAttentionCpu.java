package tech.kayys.aljabr.backend.cpu;

import tech.kayys.aljabr.core.tensor.*;
import tech.kayys.aljabr.core.memory.*;
import java.lang.foreign.*;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.*;
import java.util.Objects;
import jdk.incubator.vector.*;

public final class FlashAttentionCpu {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final int BLOCK_Q = 64;
    private static final int BLOCK_K = 64;

    private FlashAttentionCpu() {
    }

    // =========================================================
    // PUBLIC ENTRY (single-head)
    // =========================================================
    public static Tensor forward(
            Tensor Q,
            Tensor K,
            Tensor V,
            int numThreads) {
        int seqLen = (int) Q.shape().dim(0);
        int dim = (int) Q.shape().dim(1);
        CpuBuffer out = new CpuBuffer((long) seqLen * dim * Float.BYTES);
        boolean transferred = false;
        try {
            compute(
                    CpuTensorLayoutAccess.contiguousF32(Q),
                    CpuTensorLayoutAccess.contiguousF32(K),
                    CpuTensorLayoutAccess.contiguousF32(V),
                    out.segment(),
                    seqLen,
                    dim,
                    numThreads);
            Tensor result = new DefaultTensor(
                    new Shape(seqLen, dim),
                    Q.dtype(),
                    Q.device(),
                    out,
                    Q.backend()
            );
            transferred = true;
            return result;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while computing CPU flash attention", e);
        } finally {
            if (!transferred) {
                out.release();
            }
        }
    }

    /**
     * Executes the rank-2 kernel synchronously over caller-owned FFM segments.
     * Segments must remain alive and accessible until this method returns.
     *
     * <p>The {@code numThreads} argument is retained for source compatibility
     * and validated, but this segment-based entry point does not dispatch work
     * to other threads because the supplied segments may belong to a confined
     * arena. Use the tensor-based {@link #forward(Tensor, Tensor, Tensor, int)}
     * entry point when parallel execution is desired.</p>
     */
    public static void forwardSegments(
            MemorySegment Q, MemorySegment K, MemorySegment V, MemorySegment O,
            int seqLen, int dim, int numThreads) throws InterruptedException {
        Objects.requireNonNull(Q, "Q");
        Objects.requireNonNull(K, "K");
        Objects.requireNonNull(V, "V");
        Objects.requireNonNull(O, "O");
        if (seqLen < 0) throw new IllegalArgumentException("seqLen must not be negative");
        if (dim <= 0) throw new IllegalArgumentException("dim must be positive");
        if (numThreads <= 0) throw new IllegalArgumentException("numThreads must be positive");
        long bytes = Math.multiplyExact(Math.multiplyExact((long) seqLen, dim), Float.BYTES);
        if (Q.byteSize() < bytes || K.byteSize() < bytes || V.byteSize() < bytes || O.byteSize() < bytes) {
            throw new IllegalArgumentException("segments must contain seqLen * dim float elements");
        }
        if (seqLen == 0) return;
        // This API accepts caller-owned segments, which may belong to a
        // confined Arena. Execute on the caller thread rather than handing
        // those segments to executor workers.
        computeQBlock(Q, K, V, O, 0, seqLen, seqLen, dim);
        if (Thread.currentThread().isInterrupted()) {
            throw new InterruptedException("Interrupted while computing CPU flash attention");
        }
    }

    // =========================================================
    // CORE KERNEL
    // =========================================================
    private static void compute(
            MemorySegment Q,
            MemorySegment K,
            MemorySegment V,
            MemorySegment O,
            int seqLen,
            int dim,
            int numThreads) throws InterruptedException {
        if (numThreads <= 0) {
            throw new IllegalArgumentException("numThreads must be positive");
        }
        int qBlocks = (seqLen + BLOCK_Q - 1) / BLOCK_Q;
        ExecutorService pool = Executors.newFixedThreadPool(Math.min(numThreads, qBlocks));
        List<Future<?>> tasks = new ArrayList<>(qBlocks);
        boolean completed = false;
        try {
            for (int qb = 0; qb < qBlocks; qb++) {
                final int qStart = qb * BLOCK_Q;
                final int qEnd = Math.min(qStart + BLOCK_Q, seqLen);
                tasks.add(pool.submit(() -> computeQBlock(
                        Q, K, V, O, qStart, qEnd, seqLen, dim)));
            }
            for (Future<?> task : tasks) {
                try {
                    task.get();
                } catch (ExecutionException e) {
                    throw new IllegalStateException("CPU flash-attention query block failed", e.getCause());
                }
            }
            completed = true;
        } finally {
            if (completed) {
                pool.shutdown();
            } else {
                for (Future<?> task : tasks) {
                    task.cancel(true);
                }
                shutdownAndAwaitTermination(pool);
            }
        }
    }

    /**
     * Stops failed/interrupted work before the caller releases the output
     * segment that worker tasks may still be writing.
     */
    private static void shutdownAndAwaitTermination(ExecutorService pool) {
        pool.shutdownNow();
        boolean interrupted = Thread.interrupted();
        try {
            while (!pool.isTerminated()) {
                try {
                    pool.awaitTermination(1, TimeUnit.DAYS);
                } catch (InterruptedException e) {
                    interrupted = true;
                    pool.shutdownNow();
                }
            }
        } finally {
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }
    }

    // =========================================================
    // Q BLOCK COMPUTATION
    // =========================================================
    private static void computeQBlock(
            MemorySegment Q,
            MemorySegment K,
            MemorySegment V,
            MemorySegment O,
            int qStart,
            int qEnd,
            int seqLen,
            int dim) {
        float scale = (float) (1.0 / Math.sqrt(dim));

        for (int i = qStart; i < qEnd; i++) {
            if (Thread.currentThread().isInterrupted()) {
                return;
            }
            float m_i = Float.NEGATIVE_INFINITY;
            float l_i = 0f;
            float[] acc = new float[dim];
            for (int kb = 0; kb < seqLen; kb += BLOCK_K) {
                if (Thread.currentThread().isInterrupted()) {
                    return;
                }
                int kEnd = Math.min(kb + BLOCK_K, seqLen);
                for (int j = kb; j < kEnd; j++) {
                    float score = dot(Q, K, i, j, dim) * scale;
                    if (Float.isNaN(score)) {
                        throw new IllegalArgumentException("attention scores must not be NaN");
                    }
                    if (score == Float.NEGATIVE_INFINITY) continue;
                    if (score == Float.POSITIVE_INFINITY) {
                        if (m_i != Float.POSITIVE_INFINITY) {
                            // Discard finite-score contributions. The denominator
                            // must count only positive-infinity positions from here.
                            java.util.Arrays.fill(acc, 0f);
                            l_i = 0f;
                            m_i = Float.POSITIVE_INFINITY;
                        }
                        float nextDenominator = l_i + 1f;
                        float alpha = l_i / nextDenominator;
                        float beta = 1f / nextDenominator;
                        updateAccumulator(acc, V, j, dim, alpha, beta);
                        l_i = nextDenominator;
                        continue;
                    }
                    if (m_i == Float.POSITIVE_INFINITY) continue;
                    float m_new = Math.max(m_i, score);
                    float exp_old = (float) Math.exp(m_i - m_new);
                    float exp_new = (float) Math.exp(score - m_new);
                    float l_new = l_i * exp_old + exp_new;
                    float alpha = (l_i == 0f) ? 0f : (l_i * exp_old / l_new);
                    float beta = exp_new / l_new;
                    updateAccumulator(acc, V, j, dim, alpha, beta);
                    m_i = m_new;
                    l_i = l_new;
                }
            }
            // write output
            long base = (long) i * dim;
            for (int d = 0; d < dim; d++) {
                O.set(ValueLayout.JAVA_FLOAT, (base + d) * 4, acc[d]);
            }
        }
    }

    // =========================================================
    // VECTOR ACCUMULATOR UPDATE (V3 STYLE)
    // =========================================================
    private static void updateAccumulator(
            float[] acc,
            MemorySegment V,
            int j,
            int dim,
            float alpha,
            float beta) {
        int stride = SPECIES.length();
        int d = 0;
        long base = (long) j * dim;
        for (; d <= dim - stride; d += stride) {
            FloatVector vacc = FloatVector.fromArray(SPECIES, acc, d);
            FloatVector vv = FloatVector.fromMemorySegment(
                    SPECIES,
                    V,
                    (base + d) * 4,
                    ByteOrder.nativeOrder());
            vacc = vacc.mul(alpha).add(vv.mul(beta));
            vacc.intoArray(acc, d);
        }
        for (; d < dim; d++) {
            float v = V.get(ValueLayout.JAVA_FLOAT, (base + d) * 4);
            acc[d] = acc[d] * alpha + v * beta;
        }
    }

    // =========================================================
    // VECTOR DOT PRODUCT
    // =========================================================
    private static float dot(
            MemorySegment Q,
            MemorySegment K,
            int qi,
            int kj,
            int dim) {
        int stride = SPECIES.length();
        int d = 0;
        long baseQ = (long) qi * dim;
        long baseK = (long) kj * dim;
        FloatVector acc = FloatVector.zero(SPECIES);
        for (; d <= dim - stride; d += stride) {
            FloatVector vq = FloatVector.fromMemorySegment(
                    SPECIES, Q,
                    (baseQ + d) * 4,
                    ByteOrder.nativeOrder());
            FloatVector vk = FloatVector.fromMemorySegment(
                    SPECIES,
                    K,
                    (baseK + d) * 4,
                    ByteOrder.nativeOrder());
            acc = acc.add(vq.mul(vk));
        }
        float sum = acc.reduceLanes(VectorOperators.ADD);
        for (; d < dim; d++) {
            float q = Q.get(ValueLayout.JAVA_FLOAT, (baseQ + d) * 4);
            float k = K.get(ValueLayout.JAVA_FLOAT, (baseK + d) * 4);
            sum += q * k;
        }
        return sum;
    }
}