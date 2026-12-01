package tech.kayys.aljabr.models;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Conv2d;
import tech.kayys.aljabr.core.nn.GroupNorm;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.diffusion.stable.StableDiffusionTransformerConfig;

/**
 * Spatial transformer for diffusion feature maps.
 *
 * <p>Spatial normalization and channel projections are composed here; the
 * sequence-level self-attention, optional cross-attention and GEGLU residual
 * blocks are delegated to reusable {@link BasicTransformerBlock} modules.</p>
 */
public class SpatialTransformer extends UNetAttentionBlock {

    private static final int NORM_GROUPS = 32;

    private final int inChannels;
    private final int innerDim;
    private final int contextDim;
    private final List<BasicTransformerBlock> transformerBlocks;

    private final GroupNorm norm;
    private final Conv2d projIn;
    private final Conv2d projOut;

    /** @deprecated Use the constructor that accepts an explicit compute backend. */
    @Deprecated(since = "0.2.0", forRemoval = true)
    public SpatialTransformer(int inChannels, int numHeads, int headDim, int contextDim) {
        this(null, inChannels, numHeads, headDim, contextDim, 1);
    }

    public SpatialTransformer(
            ComputeBackend backend,
            int inChannels,
            int numHeads,
            int headDim,
            int contextDim) {
        this(backend, inChannels, numHeads, headDim, contextDim, 1);
    }

    /**
     * Creates a spatial transformer from a family-level sequential transformer configuration.
     */
    public SpatialTransformer(
            ComputeBackend backend,
            int inChannels,
            StableDiffusionTransformerConfig config) {
        this(
                backend,
                inChannels,
                Objects.requireNonNull(config, "config must not be null").attentionHeads(),
                config.attentionHeadDim(),
                config.contextDim(),
                config.transformerDepth());
    }

    /**
     * Creates a spatial transformer with an explicit number of sequence blocks.
     *
     * @param transformerDepth number of sequential transformer blocks
     */
    public SpatialTransformer(
            ComputeBackend backend,
            int inChannels,
            int numHeads,
            int headDim,
            int contextDim,
            int transformerDepth) {
        super(backend);
        if (inChannels <= 0 || numHeads <= 0 || headDim <= 0 || contextDim <= 0
                || transformerDepth <= 0) {
            throw new IllegalArgumentException("channel, attention and transformer-depth dimensions must be positive");
        }
        if (inChannels % NORM_GROUPS != 0) {
            throw new IllegalArgumentException(
                    "inChannels must be divisible by " + NORM_GROUPS + " for GroupNorm");
        }

        this.inChannels = inChannels;
        this.innerDim = Math.multiplyExact(numHeads, headDim);
        this.contextDim = contextDim;
        this.norm = register("norm", new GroupNorm(backend, NORM_GROUPS, inChannels));
        this.projIn = register("proj_in", new Conv2d(backend, inChannels, innerDim, 1, 1, 0));

        List<BasicTransformerBlock> blocks = new ArrayList<>(transformerDepth);
        for (int index = 0; index < transformerDepth; index++) {
            BasicTransformerBlock block = register(
                    "transformer_blocks." + index,
                    new BasicTransformerBlock(backend, innerDim, numHeads, contextDim));
            blocks.add(block);
        }
        this.transformerBlocks = List.copyOf(blocks);
        this.projOut = register("proj_out", new Conv2d(backend, innerDim, inChannels, 1, 1, 0));
    }

    @Override
    public Tensor forward(Tensor input) {
        return forward(input, null);
    }

    /**
     * Forward pass with optional context.
     *
     * @param input spatial features with shape [N, inChannels, H, W]
     * @param context optional context with shape [N, sequenceLength, contextDim]
     * @return spatial features with shape [N, inChannels, H, W]
     */
    public Tensor forward(Tensor input, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        validateInputBackend(input);
        if (input.shape().rank() != 4 || input.shape().dim(1) != inChannels) {
            throw new IllegalArgumentException(
                    "SpatialTransformer expected [N, " + inChannels + ", H, W] input but got " + input.shape());
        }
        if (context != null) {
            validateInputBackend(context);
            if (context.shape().rank() != 3
                    || context.shape().dim(0) != input.shape().dim(0)
                    || context.shape().dim(2) != contextDim) {
                throw new IllegalArgumentException(
                        "context must have shape [N, sequenceLength, " + contextDim + "]");
            }
        }

        long[] shape = input.shape().dims();
        int batch = Math.toIntExact(shape[0]);
        int height = Math.toIntExact(shape[2]);
        int width = Math.toIntExact(shape[3]);
        int sequenceLength = Math.multiplyExact(height, width);

        Tensor normalized = null;
        Tensor projectedInput = null;
        Tensor sequence = null;
        Tensor spatial = null;
        Tensor projectedOutput = null;
        try {
            normalized = norm.forward(input);
            projectedInput = projIn.forward(normalized);
            Tensor flattened = projectedInput.reshape(batch, innerDim, sequenceLength);
            try {
                sequence = flattened.transpose();
            } finally {
                flattened.release();
            }

            for (BasicTransformerBlock block : transformerBlocks) {
                Tensor next = block.forward(sequence, context);
                sequence.release();
                sequence = next;
            }

            Tensor channelsFirst = sequence.transpose();
            try {
                spatial = channelsFirst.reshape(batch, innerDim, height, width);
            } finally {
                channelsFirst.release();
            }
            projectedOutput = projOut.forward(spatial);
            return projectedOutput.add(input);
        } finally {
            if (projectedOutput != null) projectedOutput.release();
            if (spatial != null) spatial.release();
            if (sequence != null) sequence.release();
            if (projectedInput != null) projectedInput.release();
            if (normalized != null) normalized.release();
        }
    }

    public int inChannels() {
        return inChannels;
    }

    public int innerDim() {
        return innerDim;
    }

    public int contextDim() {
        return contextDim;
    }

    public int transformerDepth() {
        return transformerBlocks.size();
    }

    public List<BasicTransformerBlock> transformerBlocks() {
        return transformerBlocks;
    }
}
