package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Conv2d;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.ResnetBlock2D;
import tech.kayys.aljabr.models.UNetAttentionBlock;
import tech.kayys.aljabr.models.UNetAttentionFactory;

/**
 * Diffusers-named Stable Diffusion down block.
 *
 * <p>Each ResNet output (after optional cross-attention) and the optional
 * downsample output is returned as a residual sample for the matching up
 * path. Module registration uses the Diffusers hierarchy so state-dictionary
 * paths remain model-family stable.</p>
 *
 * <p>The initial implementation supports additive-time ResNets and
 * single-depth attention blocks. Higher transformer depths require an
 * attention factory that exposes depth explicitly.</p>
 */
public final class StableDiffusionDownBlock2D extends NNModule {

    private final List<ResnetBlock2D> resnets;
    private final List<UNetAttentionBlock> attentions;
    private final Conv2d downsampler;
    private final int inChannels;
    private final int outChannels;
    private final int timeEmbeddingChannels;
    private final int contextDim;

    public StableDiffusionDownBlock2D(
            ComputeBackend backend,
            int stageIndex,
            int inChannels,
            int outChannels,
            int layers,
            int timeEmbeddingChannels,
            int attentionHeads,
            int contextDim,
            int transformerDepth,
            boolean crossAttention,
            boolean downsample,
            UNetAttentionFactory attentionFactory) {
        super(backend);
        if (stageIndex < 0 || inChannels <= 0 || outChannels <= 0
                || layers <= 0 || timeEmbeddingChannels <= 0) {
            throw new IllegalArgumentException("stage index, channels, and layer dimensions must be valid");
        }
        if (outChannels % 32 != 0) {
            throw new IllegalArgumentException("outChannels must be divisible by 32 for GroupNorm");
        }
        if (transformerDepth != 1) {
            throw new IllegalArgumentException("this block currently supports transformerDepth=1 only");
        }
        if (crossAttention) {
            if (attentionHeads <= 0 || contextDim <= 0) {
                throw new IllegalArgumentException("cross-attention requires positive heads and context dimension");
            }
            Objects.requireNonNull(attentionFactory, "attentionFactory must not be null");
        } else if (attentionHeads != 0 || contextDim != 0) {
            throw new IllegalArgumentException("ResNet-only blocks must use zero attention heads and context dimension");
        }

        this.inChannels = inChannels;
        this.outChannels = outChannels;
        this.timeEmbeddingChannels = timeEmbeddingChannels;
        this.contextDim = crossAttention ? contextDim : 0;
        List<ResnetBlock2D> resnetModules = new ArrayList<>(layers);
        List<UNetAttentionBlock> attentionModules = new ArrayList<>(crossAttention ? layers : 0);
        int currentChannels = inChannels;
        for (int index = 0; index < layers; index++) {
            ResnetBlock2D resnet = register("resnets." + index,
                    new ResnetBlock2D(backend, currentChannels, outChannels, timeEmbeddingChannels));
            resnetModules.add(resnet);
            currentChannels = outChannels;
            if (crossAttention) {
                UNetAttentionBlock attention = Objects.requireNonNull(
                        attentionFactory.create(backend, outChannels, attentionHeads,
                                outChannels / attentionHeads, contextDim),
                        "attentionFactory returned null");
                attentionModules.add(register("attentions." + index, attention));
            }
        }
        this.resnets = List.copyOf(resnetModules);
        this.attentions = List.copyOf(attentionModules);
        this.downsampler = downsample
                ? register("downsamplers.0.conv",
                        new Conv2d(backend, outChannels, outChannels, 3, 2, 1))
                : null;
    }

    @Override
    public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException(
                "StableDiffusionDownBlock2D requires timestep embedding and optional context");
    }

    public Output forward(Tensor input, Tensor timeEmbedding, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        validateInputBackend(input);
        if (input.shape().rank() != 4 || input.shape().dim(1) != inChannels) {
            throw new IllegalArgumentException("input must have NCHW shape with " + inChannels + " channels");
        }
        Objects.requireNonNull(timeEmbedding, "timeEmbedding must not be null");
        validateInputBackend(timeEmbedding);
        if (timeEmbedding.shape().rank() != 2 || timeEmbedding.shape().dim(0) != input.shape().dim(0)) {
            throw new IllegalArgumentException("timeEmbedding must have shape [N, timeEmbeddingChannels]");
        }
        if (!attentions.isEmpty()) {
            Objects.requireNonNull(context, "context is required by this cross-attention block");
            validateInputBackend(context);
            if (context.shape().rank() != 3 || context.shape().dim(0) != input.shape().dim(0)) {
                throw new IllegalArgumentException("context must have shape [N, sequenceLength, contextDim]");
            }
        } else if (context != null) {
            throw new IllegalArgumentException("context supplied to a ResNet-only down block");
        }

        Tensor hidden = input;
        List<Tensor> residualSamples = new ArrayList<>(resnets.size() + (downsampler == null ? 0 : 1));
        for (int index = 0; index < resnets.size(); index++) {
            hidden = resnets.get(index).forward(hidden, timeEmbedding);
            if (!attentions.isEmpty()) {
                hidden = attentions.get(index).forward(hidden, context);
            }
            residualSamples.add(hidden);
        }
        if (downsampler != null) {
            hidden = downsampler.forward(hidden);
            residualSamples.add(hidden);
        }
        return new Output(hidden, residualSamples);
    }

    public int inChannels() { return inChannels; }
    public int timeEmbeddingChannels() { return timeEmbeddingChannels; }
    public int contextDim() { return contextDim; }
    public int outChannels() { return outChannels; }
    public int residualSampleCount() { return resnets.size() + (downsampler == null ? 0 : 1); }
    public boolean hasCrossAttention() { return !attentions.isEmpty(); }
    public boolean hasDownsampler() { return downsampler != null; }

    /** Tensors are borrowed from the forward graph; the caller owns graph lifetime. */
    public record Output(Tensor hidden, List<Tensor> residualSamples) {
        public Output {
            Objects.requireNonNull(hidden, "hidden must not be null");
            residualSamples = List.copyOf(Objects.requireNonNull(
                    residualSamples, "residualSamples must not be null"));
        }
    }
}
