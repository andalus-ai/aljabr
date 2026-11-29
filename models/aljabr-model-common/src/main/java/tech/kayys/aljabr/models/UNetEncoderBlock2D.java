package tech.kayys.aljabr.models;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;

/** Encoder stage with configurable residual depth and pluggable attention. */
public final class UNetEncoderBlock2D extends NNModule {
    private final List<ResnetBlock2D> residualBlocks;
    private final List<UNetAttentionBlock> attentions;

    public UNetEncoderBlock2D(ComputeBackend backend, int inChannels, int outChannels,
            int timeEmbeddingDim, Integer attentionHeads, int attentionHeadDim, int contextDim) {
        this(backend, inChannels, outChannels, timeEmbeddingDim, attentionHeads,
                attentionHeadDim, contextDim, 1);
    }

    public UNetEncoderBlock2D(ComputeBackend backend, int inChannels, int outChannels,
            int timeEmbeddingDim, Integer attentionHeads, int attentionHeadDim,
            int contextDim, int residualBlockCount) {
        this(backend, inChannels, outChannels, timeEmbeddingDim, attentionHeads,
                attentionHeadDim, contextDim, residualBlockCount, UNetAttentionFactory.spatialTransformer());
    }

    public UNetEncoderBlock2D(ComputeBackend backend, int inChannels, int outChannels,
            int timeEmbeddingDim, Integer attentionHeads, int attentionHeadDim,
            int contextDim, int residualBlockCount, UNetAttentionFactory attentionFactory) {
        super(backend);
        if (residualBlockCount <= 0) throw new IllegalArgumentException("residualBlockCount must be positive");
        if (attentionHeads != null && attentionHeads <= 0) throw new IllegalArgumentException("attentionHeads must be positive");
        if (attentionHeads != null) Objects.requireNonNull(attentionFactory, "attentionFactory must not be null");
        List<ResnetBlock2D> blocks = new ArrayList<>(residualBlockCount);
        List<UNetAttentionBlock> attentionBlocks = new ArrayList<>(residualBlockCount);
        int currentChannels = inChannels;
        for (int i = 0; i < residualBlockCount; i++) {
            blocks.add(register(i == 0 ? "resnet" : "resnet_" + i,
                    new ResnetBlock2D(backend, currentChannels, outChannels, timeEmbeddingDim)));
            currentChannels = outChannels;
            if (attentionHeads != null) {
                attentionBlocks.add(register(i == 0 ? "attention" : "attention_" + i,
                        Objects.requireNonNull(attentionFactory.create(
                                backend, outChannels, attentionHeads, attentionHeadDim, contextDim),
                                "attentionFactory returned null")));
            }
        }
        residualBlocks = List.copyOf(blocks);
        attentions = List.copyOf(attentionBlocks);
    }

    @Override public Tensor forward(Tensor input) { return forward(input, null, null); }

    public Tensor forward(Tensor input, Tensor timeEmbedding, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        Tensor hidden = input;
        for (int i = 0; i < residualBlocks.size(); i++) {
            hidden = residualBlocks.get(i).forward(hidden, timeEmbedding);
            if (!attentions.isEmpty()) hidden = attentions.get(i).forward(hidden, context);
        }
        return hidden;
    }

    public int residualBlockCount() { return residualBlocks.size(); }
    public boolean hasAttention() { return !attentions.isEmpty(); }
}
