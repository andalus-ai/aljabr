package tech.kayys.aljabr.core.nn;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Multi-head cross-attention with independent query and context dimensions.
 *
 * <p>Query tensors use {@code [batch, querySequence, queryDim]} and context
 * tensors use {@code [batch, contextSequence, contextDim]}. The projected
 * attention width is independent of both input widths; the output is
 * {@code [batch, querySequence, outputDim]}.</p>
 *
 * <p>This primitive owns all projection modules. Inputs are borrowed and the
 * returned tensor is newly owned by the caller.</p>
 */
public final class CrossAttention extends NNModule {

    private final long queryDim;
    private final long contextDim;
    private final long innerDim;
    private final long outputDim;
    private final int numHeads;
    private final long headDim;
    private final Linear queryProjection;
    private final Linear keyProjection;
    private final Linear valueProjection;
    private final Linear outputProjection;

    public CrossAttention(
            ComputeBackend backend,
            long queryDim,
            long contextDim,
            long innerDim,
            long outputDim,
            int numHeads) {
        super(backend);
        if (queryDim <= 0 || contextDim <= 0 || innerDim <= 0 || outputDim <= 0
                || numHeads <= 0 || innerDim % numHeads != 0) {
            throw new IllegalArgumentException(
                    "dimensions must be positive and innerDim must be divisible by numHeads");
        }
        this.queryDim = queryDim;
        this.contextDim = contextDim;
        this.innerDim = innerDim;
        this.outputDim = outputDim;
        this.numHeads = numHeads;
        this.headDim = innerDim / numHeads;

        this.queryProjection = registerModule("query", new Linear(backend, queryDim, innerDim));
        this.keyProjection = registerModule("key", new Linear(backend, contextDim, innerDim));
        this.valueProjection = registerModule("value", new Linear(backend, contextDim, innerDim));
        this.outputProjection = registerModule("output", new Linear(backend, innerDim, outputDim));
    }

    /**
     * Cross-attention requires both a query and a context tensor; the unary
     * {@link NNModule} entry point is intentionally unsupported.
     */
    @Override
    public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException(
                "CrossAttention requires query and context; use forward(query, context)");
    }

    /** Computes cross-attention without an attention mask or causal restriction. */
    public Tensor forward(Tensor query, Tensor context) {
        return forward(query, context, null, false);
    }

    /**
     * Computes cross-attention.
     *
     * @param query query sequence with shape {@code [batch, querySequence, queryDim]}
     * @param context key/value sequence with shape {@code [batch, contextSequence, contextDim]}
     * @param attentionMask optional additive mask with shape
     *        {@code [querySequence, contextSequence]} or
     *        {@code [batch, querySequence, contextSequence]}
     * @param causal whether to apply a causal restriction
     * @return newly owned output with shape {@code [batch, querySequence, outputDim]}
     */
    public Tensor forward(Tensor query, Tensor context, Tensor attentionMask, boolean causal) {
        Objects.requireNonNull(query, "query must not be null");
        Objects.requireNonNull(context, "context must not be null");
        validateInputBackend(query);
        validateInputBackend(context);
        if (attentionMask != null) {
            validateInputBackend(attentionMask);
        }
        requireSequenceShape("query", query, queryDim);
        requireSequenceShape("context", context, contextDim);
        if (query.shape().dim(0) != context.shape().dim(0)) {
            throw new IllegalArgumentException("query and context batch sizes must match");
        }

        long batch = query.shape().dim(0);
        long queryLength = query.shape().dim(1);
        long contextLength = context.shape().dim(1);
        if (attentionMask != null
                && !((attentionMask.shape().rank() == 2
                        && attentionMask.shape().dim(0) == queryLength
                        && attentionMask.shape().dim(1) == contextLength)
                    || (attentionMask.shape().rank() == 3
                        && attentionMask.shape().dim(0) == batch
                        && attentionMask.shape().dim(1) == queryLength
                        && attentionMask.shape().dim(2) == contextLength))) {
            throw new IllegalArgumentException(
                    "attention mask must have shape [querySequence, contextSequence] "
                            + "or [batch, querySequence, contextSequence]");
        }

        Tensor q = projectAndSplit(queryProjection, query, batch, queryLength, queryDim);
        Tensor k = projectAndSplit(keyProjection, context, batch, contextLength, contextDim);
        Tensor v = projectAndSplit(valueProjection, context, batch, contextLength, contextDim);
        Tensor attended = null;
        Tensor merged = null;
        Tensor flattened = null;
        try {
            attended = query.backend().attention(q, k, v, attentionMask, causal);
            merged = attended.transpose(1, 2).reshape(batch, queryLength, innerDim);
            flattened = merged.reshape(Math.multiplyExact(batch, queryLength), innerDim);
            Tensor projected = outputProjection.forward(flattened);
            try {
                return projected.reshape(batch, queryLength, outputDim);
            } finally {
                projected.release();
            }
        } finally {
            if (flattened != null) flattened.release();
            if (merged != null) merged.release();
            if (attended != null) attended.release();
            q.release();
            k.release();
            v.release();
        }
    }

    private Tensor projectAndSplit(
            Linear projection, Tensor input, long batch, long sequenceLength, long inputDim) {
        Tensor flattened = input.reshape(Math.multiplyExact(batch, sequenceLength), inputDim);
        Tensor projected = null;
        Tensor shaped = null;
        try {
            projected = projection.forward(flattened);
            shaped = projected.reshape(batch, sequenceLength, numHeads, headDim);
            return shaped.transpose(1, 2);
        } finally {
            if (shaped != null) shaped.release();
            if (projected != null) projected.release();
            flattened.release();
        }
    }

    private static void requireSequenceShape(String name, Tensor tensor, long dimension) {
        if (tensor.shape().rank() != 3 || tensor.shape().dim(2) != dimension) {
            throw new IllegalArgumentException(
                    name + " must have shape [batch, sequence, " + dimension + "]");
        }
    }

    public long queryDim() { return queryDim; }
    public long contextDim() { return contextDim; }
    public long innerDim() { return innerDim; }
    public long outputDim() { return outputDim; }
    public int numHeads() { return numHeads; }
    public long headDim() { return headDim; }
}
