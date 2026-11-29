package tech.kayys.aljabr.models;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;

/** Reusable UNet bottleneck stage with residual processing and pluggable spatial attention. */
public final class UNetMidBlock2D extends NNModule {

    private final ResnetBlock2D resnet;
    private final UNetAttentionBlock attention;

    public UNetMidBlock2D(
            ComputeBackend backend, int channels, int timeEmbeddingDim,
            Integer attentionHeads, int attentionHeadDim, int contextDim) {
        this(backend, channels, timeEmbeddingDim, attentionHeads,
                attentionHeadDim, contextDim, UNetAttentionFactory.spatialTransformer());
    }

    public UNetMidBlock2D(
            ComputeBackend backend, int channels, int timeEmbeddingDim,
            Integer attentionHeads, int attentionHeadDim, int contextDim,
            UNetAttentionFactory attentionFactory) {
        super(backend);
        this.resnet = register("resnet", new ResnetBlock2D(
                backend, channels, channels, timeEmbeddingDim));
        if (attentionHeads != null && attentionHeads <= 0) {
            throw new IllegalArgumentException("attentionHeads must be positive when attention is enabled");
        }
        this.attention = attentionHeads == null ? null : register(
                "attention", Objects.requireNonNull(
                        Objects.requireNonNull(attentionFactory, "attentionFactory must not be null")
                                .create(backend, channels, attentionHeads, attentionHeadDim, contextDim),
                        "attentionFactory returned null"));
    }

    @Override
    public Tensor forward(Tensor input) {
        return forward(input, null, null);
    }

    public Tensor forward(Tensor input, Tensor timeEmbedding, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        Tensor hidden = resnet.forward(input, timeEmbedding);
        return attention == null ? hidden : attention.forward(hidden, context);
    }

    public boolean hasAttention() { return attention != null; }
}
