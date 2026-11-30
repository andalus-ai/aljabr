package tech.kayys.aljabr.models;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.CrossAttention;
import tech.kayys.aljabr.core.nn.GEGLU;
import tech.kayys.aljabr.core.nn.LayerNorm;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.MultiheadAttention;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Reusable sequence transformer block for diffusion architectures.
 *
 * <p>The block applies pre-normalized self-attention, optional cross-attention,
 * and a GEGLU feed-forward network, each with its own residual connection.
 * Inputs use {@code [batch, sequence, innerDim]} layout. Context, when
 * supplied, uses {@code [batch, contextSequence, contextDim]} layout.</p>
 *
 * <p>This is the conventional sequential-attention block used by Stable
 * Diffusion-style architectures. Architectures with joint or parallel
 * attention (for example, Flux) should use their own block composition.</p>
 *
 * <p>The block owns its parameters and child modules. Inputs are borrowed;
 * the returned tensor is newly owned by the caller.</p>
 */
public final class BasicTransformerBlock extends NNModule {

    private final int innerDim;
    private final int contextDim;
    private final LayerNorm norm1;
    private final MultiheadAttention selfAttention;
    private final LayerNorm norm2;
    private final CrossAttention crossAttention;
    private final LayerNorm norm3;
    private final GEGLU feedForwardInput;
    private final Linear feedForwardOutput;

    public BasicTransformerBlock(
            ComputeBackend backend,
            int innerDim,
            int numHeads,
            int contextDim) {
        super(backend);
        if (innerDim <= 0 || numHeads <= 0 || contextDim <= 0 || innerDim % numHeads != 0) {
            throw new IllegalArgumentException(
                    "innerDim, contextDim and numHeads must be positive and innerDim divisible by numHeads");
        }
        this.innerDim = innerDim;
        this.contextDim = contextDim;

        this.norm1 = register("norm1", new LayerNorm(backend, innerDim));
        this.selfAttention = register("attn1", new MultiheadAttention(backend, innerDim, numHeads));
        this.norm2 = register("norm2", new LayerNorm(backend, innerDim));
        this.crossAttention = register("attn2",
                new CrossAttention(backend, innerDim, contextDim, innerDim, innerDim, numHeads));
        this.norm3 = register("norm3", new LayerNorm(backend, innerDim));
        this.feedForwardInput = register("ff_net_primary",
                new GEGLU(backend, innerDim, Math.multiplyExact(innerDim, 4L)));
        this.feedForwardOutput = register("ff_net_secondary",
                new Linear(backend, Math.multiplyExact(innerDim, 4L), innerDim));
    }

    @Override
    public Tensor forward(Tensor input) {
        return forward(input, null);
    }

    /**
     * Applies the block to a batch-first sequence.
     *
     * @param input sequence tensor with shape {@code [batch, sequence, innerDim]}
     * @param context optional conditioning tensor with shape
     *        {@code [batch, contextSequence, contextDim]}
     * @return newly owned tensor with the same shape as input
     */
    public Tensor forward(Tensor input, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        validateInputBackend(input);
        requireSequenceShape("input", input, innerDim);
        if (context != null) {
            validateInputBackend(context);
            requireSequenceShape("context", context, contextDim);
            if (context.shape().dim(0) != input.shape().dim(0)) {
                throw new IllegalArgumentException("input and context batch sizes must match");
            }
        }

        Tensor normalizedSelf = null;
        Tensor attendedSelf = null;
        Tensor afterSelf = null;
        Tensor normalizedCross = null;
        Tensor attendedCross = null;
        Tensor afterCross = null;
        Tensor normalizedFeedForward = null;
        Tensor gated = null;
        Tensor projected = null;
        Tensor result = null;
        Tensor residual = input;
        try {
            normalizedSelf = norm1.forward(input);
            attendedSelf = selfAttention.forward(normalizedSelf);
            afterSelf = attendedSelf.add(input);
            residual = afterSelf;

            if (context != null) {
                normalizedCross = norm2.forward(afterSelf);
                attendedCross = crossAttention.forward(normalizedCross, context);
                afterCross = attendedCross.add(afterSelf);
                residual = afterCross;
            }

            normalizedFeedForward = norm3.forward(residual);
            gated = feedForwardInput.forward(normalizedFeedForward);
            projected = feedForwardOutput.forward(gated);
            result = projected.add(residual);
            return result;
        } finally {
            if (projected != null) projected.release();
            if (gated != null) gated.release();
            if (normalizedFeedForward != null) normalizedFeedForward.release();
            if (afterCross != null) afterCross.release();
            if (attendedCross != null) attendedCross.release();
            if (normalizedCross != null) normalizedCross.release();
            if (afterSelf != null) afterSelf.release();
            if (attendedSelf != null) attendedSelf.release();
            if (normalizedSelf != null) normalizedSelf.release();
        }
    }

    private static void requireSequenceShape(String name, Tensor tensor, int featureDim) {
        if (tensor.shape().rank() != 3 || tensor.shape().dim(2) != featureDim) {
            throw new IllegalArgumentException(
                    name + " must have shape [batch, sequence, " + featureDim + "]");
        }
    }

    public int innerDim() {
        return innerDim;
    }

    public int contextDim() {
        return contextDim;
    }
}
