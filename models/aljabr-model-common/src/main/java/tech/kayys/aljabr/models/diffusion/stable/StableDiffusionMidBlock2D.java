package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.ResnetBlock2D;
import tech.kayys.aljabr.models.UNetAttentionBlock;
import tech.kayys.aljabr.models.UNetAttentionFactory;

/**
 * Diffusers-compatible cross-attention UNet bottleneck.
 *
 * <p>Registers children as {@code resnets.<index>} and
 * {@code attentions.<index>}. Execution follows the Diffusers ordering:
 * initial ResNet, then attention/ResNet pairs. This class intentionally
 * supports transformer depth one and additive timestep injection only.</p>
 */
public final class StableDiffusionMidBlock2D extends NNModule {

    private final List<ResnetBlock2D> resnets;
    private final List<UNetAttentionBlock> attentions;
    private final int channels;
    private final int timeEmbeddingChannels;
    private final int contextDim;

    public StableDiffusionMidBlock2D(
            ComputeBackend backend,
            int channels,
            int timeEmbeddingChannels,
            int attentionHeads,
            int contextDim,
            int transformerDepth,
            int attentionResnetPairs,
            UNetAttentionFactory attentionFactory) {
        super(backend);
        if (channels <= 0 || channels % 32 != 0 || timeEmbeddingChannels <= 0) {
            throw new IllegalArgumentException("channels must be positive and divisible by 32; time embedding must be positive");
        }
        if (attentionHeads <= 0 || channels % attentionHeads != 0 || contextDim <= 0) {
            throw new IllegalArgumentException("attention heads must divide channels and context dimension must be positive");
        }
        if (transformerDepth != 1) {
            throw new IllegalArgumentException("this mid block currently supports transformerDepth=1 only");
        }
        if (attentionResnetPairs <= 0) {
            throw new IllegalArgumentException("attentionResnetPairs must be positive");
        }
        Objects.requireNonNull(attentionFactory, "attentionFactory must not be null");
        this.channels = channels;
        this.timeEmbeddingChannels = timeEmbeddingChannels;
        this.contextDim = contextDim;

        List<ResnetBlock2D> resnetModules = new ArrayList<>(attentionResnetPairs + 1);
        List<UNetAttentionBlock> attentionModules = new ArrayList<>(attentionResnetPairs);
        resnetModules.add(register("resnets.0",
                new ResnetBlock2D(backend, channels, channels, timeEmbeddingChannels)));
        for (int index = 0; index < attentionResnetPairs; index++) {
            UNetAttentionBlock attention = Objects.requireNonNull(
                    attentionFactory.create(backend, channels, attentionHeads,
                            channels / attentionHeads, contextDim),
                    "attentionFactory returned null");
            attentionModules.add(register("attentions." + index, attention));
            resnetModules.add(register("resnets." + (index + 1),
                    new ResnetBlock2D(backend, channels, channels, timeEmbeddingChannels)));
        }
        this.resnets = List.copyOf(resnetModules);
        this.attentions = List.copyOf(attentionModules);
    }

    @Override
    public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException(
                "StableDiffusionMidBlock2D requires timestep embedding and cross-attention context");
    }

    public Tensor forward(Tensor input, Tensor timeEmbedding, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        Objects.requireNonNull(timeEmbedding, "timeEmbedding must not be null");
        Objects.requireNonNull(context, "context must not be null");
        validateInputBackend(input);
        validateInputBackend(timeEmbedding);
        validateInputBackend(context);
        if (input.shape().rank() != 4 || input.shape().dim(1) != channels) {
            throw new IllegalArgumentException("input must have NCHW shape with " + channels + " channels");
        }
        if (timeEmbedding.shape().rank() != 2 || timeEmbedding.shape().dim(0) != input.shape().dim(0)
                || timeEmbedding.shape().dim(1) != timeEmbeddingChannels) {
            throw new IllegalArgumentException("timeEmbedding must have shape [N, timeEmbeddingChannels]");
        }
        if (context.shape().rank() != 3 || context.shape().dim(0) != input.shape().dim(0)
                || context.shape().dim(2) != contextDim) {
            throw new IllegalArgumentException("context must have shape [N, sequenceLength, contextDim]");
        }

        Tensor hidden = resnets.get(0).forward(input, timeEmbedding);
        for (int index = 0; index < attentions.size(); index++) {
            hidden = attentions.get(index).forward(hidden, context);
            hidden = resnets.get(index + 1).forward(hidden, timeEmbedding);
        }
        return hidden;
    }

    public int channels() { return channels; }
    public int timeEmbeddingChannels() { return timeEmbeddingChannels; }
    public int contextDim() { return contextDim; }
    public int attentionResnetPairCount() { return attentions.size(); }
    public int resnetCount() { return resnets.size(); }
}
