package tech.kayys.aljabr.models;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.nn.Upsample2d;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOps;

/** Decoder stage that fuses a skip then applies configurable residual and attention modules. */
public final class UNetDecoderBlock2D extends NNModule {
    private final Upsample2d upsample;
    private final List<ResnetBlock2D> residualBlocks;
    private final List<UNetAttentionBlock> attentions;

    public UNetDecoderBlock2D(ComputeBackend backend, int hiddenChannels, int skipChannels,
            int outChannels, int timeEmbeddingDim, Integer attentionHeads,
            int attentionHeadDim, int contextDim) {
        this(backend, hiddenChannels, skipChannels, outChannels, timeEmbeddingDim,
                attentionHeads, attentionHeadDim, contextDim, 2);
    }

    /** @param residualBlockCount includes the first block that fuses the skip */
    public UNetDecoderBlock2D(ComputeBackend backend, int hiddenChannels, int skipChannels,
            int outChannels, int timeEmbeddingDim, Integer attentionHeads,
            int attentionHeadDim, int contextDim, int residualBlockCount) {
        this(backend, hiddenChannels, skipChannels, outChannels, timeEmbeddingDim,
                attentionHeads, attentionHeadDim, contextDim, residualBlockCount,
                UNetAttentionFactory.spatialTransformer());
    }

    public UNetDecoderBlock2D(ComputeBackend backend, int hiddenChannels, int skipChannels,
            int outChannels, int timeEmbeddingDim, Integer attentionHeads,
            int attentionHeadDim, int contextDim, int residualBlockCount,
            UNetAttentionFactory attentionFactory) {
        super(backend);
        if (residualBlockCount <= 0) throw new IllegalArgumentException("residualBlockCount must be positive");
        if (attentionHeads != null && attentionHeads <= 0) throw new IllegalArgumentException("attentionHeads must be positive");
        if (attentionHeads != null) Objects.requireNonNull(attentionFactory, "attentionFactory must not be null");
        upsample = register("upsample", new Upsample2d(backend, 2.0f));
        List<ResnetBlock2D> blocks = new ArrayList<>(residualBlockCount);
        List<UNetAttentionBlock> attentionBlocks = new ArrayList<>(residualBlockCount);
        for (int i = 0; i < residualBlockCount; i++) {
            int inputChannels = i == 0 ? Math.addExact(hiddenChannels, skipChannels) : outChannels;
            blocks.add(register(i == 0 ? "resnet_in" : "resnet_" + i,
                    new ResnetBlock2D(backend, inputChannels, outChannels, timeEmbeddingDim)));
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

    @Override public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException("UNetDecoderBlock2D requires an encoder skip tensor and optional conditioning");
    }

    public Tensor forward(Tensor input, Tensor skip, Tensor timeEmbedding, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        Objects.requireNonNull(skip, "skip must not be null");
        if (input.shape().rank() != 4 || skip.shape().rank() != 4
                || input.shape().dim(0) != skip.shape().dim(0)) {
            throw new IllegalArgumentException("decoder input and skip must be rank-4 tensors with matching batches");
        }
        Tensor resized = upsample.forwardTo(input, skip);
        Tensor hidden = TensorOps.cat(List.of(resized, skip), 1);
        for (int i = 0; i < residualBlocks.size(); i++) {
            hidden = residualBlocks.get(i).forward(hidden, timeEmbedding);
            if (!attentions.isEmpty()) hidden = attentions.get(i).forward(hidden, context);
        }
        return hidden;
    }

    public int residualBlockCount() { return residualBlocks.size(); }
    public boolean hasAttention() { return !attentions.isEmpty(); }
}
