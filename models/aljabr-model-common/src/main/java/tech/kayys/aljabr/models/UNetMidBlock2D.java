package tech.kayys.aljabr.models;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;

/** Bottleneck stage with configurable residual depth and pluggable attention. */
public final class UNetMidBlock2D extends NNModule {

    private final List<ResnetBlock2D> residualBlocks;
    private final List<UNetAttentionBlock> attentions;

    /** Source-compatible constructor retaining one residual block and default attention. */
    public UNetMidBlock2D(ComputeBackend backend, int channels, int timeEmbeddingDim,
            Integer attentionHeads, int attentionHeadDim, int contextDim) {
        this(backend, channels, timeEmbeddingDim, attentionHeads, attentionHeadDim,
                contextDim, 1, UNetAttentionFactory.spatialTransformer());
    }

    /** Source-compatible constructor retaining configurable residual depth. */
    public UNetMidBlock2D(ComputeBackend backend, int channels, int timeEmbeddingDim,
            Integer attentionHeads, int attentionHeadDim, int contextDim, int residualBlockCount) {
        this(backend, channels, timeEmbeddingDim, attentionHeads, attentionHeadDim,
                contextDim, residualBlockCount, UNetAttentionFactory.spatialTransformer());
    }

    /** Source-compatible constructor for a custom attention provider and one residual block. */
    public UNetMidBlock2D(ComputeBackend backend, int channels, int timeEmbeddingDim,
            Integer attentionHeads, int attentionHeadDim, int contextDim, UNetAttentionFactory attentionFactory) {
        this(backend, channels, timeEmbeddingDim, attentionHeads, attentionHeadDim,
                contextDim, 1, attentionFactory);
    }

    public UNetMidBlock2D(ComputeBackend backend, int channels, int timeEmbeddingDim,
            Integer attentionHeads, int attentionHeadDim, int contextDim,
            int residualBlockCount, UNetAttentionFactory attentionFactory) {
        super(backend);
        if (channels <= 0 || timeEmbeddingDim <= 0 || contextDim <= 0) {
            throw new IllegalArgumentException("mid-block dimensions must be positive");
        }
        if (residualBlockCount <= 0) {
            throw new IllegalArgumentException("residualBlockCount must be positive");
        }
        if (attentionHeads != null && attentionHeads <= 0) {
            throw new IllegalArgumentException("attentionHeads must be positive when attention is enabled");
        }
        if (attentionHeads != null && channels % attentionHeads != 0) {
            throw new IllegalArgumentException("channels must be divisible by attentionHeads");
        }
        Objects.requireNonNull(attentionFactory, "attentionFactory must not be null");

        List<ResnetBlock2D> blocks = new ArrayList<>(residualBlockCount);
        List<UNetAttentionBlock> attentionBlocks = new ArrayList<>(residualBlockCount);
        for (int index = 0; index < residualBlockCount; index++) {
            blocks.add(register(index == 0 ? "resnet" : "resnet_" + index,
                    new ResnetBlock2D(backend, channels, channels, timeEmbeddingDim)));
            if (attentionHeads != null) {
                attentionBlocks.add(register(index == 0 ? "attention" : "attention_" + index,
                        attentionFactory.create(backend, channels, attentionHeads, attentionHeadDim, contextDim)));
            }
        }
        residualBlocks = List.copyOf(blocks);
        attentions = List.copyOf(attentionBlocks);
    }

    @Override
    public Tensor forward(Tensor input) {
        return forward(input, null, null);
    }

    public Tensor forward(Tensor input, Tensor timeEmbedding, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        Tensor hidden = input;
        for (int index = 0; index < residualBlocks.size(); index++) {
            hidden = residualBlocks.get(index).forward(hidden, timeEmbedding);
            if (!attentions.isEmpty()) {
                hidden = attentions.get(index).forward(hidden, context);
            }
        }
        return hidden;
    }

    public int residualBlockCount() { return residualBlocks.size(); }
    public boolean hasAttention() { return !attentions.isEmpty(); }
}
