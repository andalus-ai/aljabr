package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Conv2d;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.nn.Upsample2d;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOps;
import tech.kayys.aljabr.models.ResnetBlock2D;
import tech.kayys.aljabr.models.UNetAttentionBlock;
import tech.kayys.aljabr.models.UNetAttentionFactory;

/**
 * Diffusers-named Stable Diffusion up block with ordered skip fusion.
 *
 * <p>Each ResNet consumes one encoder residual sample. The supplied samples
 * are ordered as they are popped from the UNet skip stack (last pushed first).
 * Optional nearest-neighbor upsampling followed by a learned 3x3 convolution
 * occurs after all residual/attention layers.</p>
 */
public final class StableDiffusionUpBlock2D extends NNModule {

    private final List<ResnetBlock2D> resnets;
    private final List<UNetAttentionBlock> attentions;
    private final Upsampler upsampler;
    private final int hiddenChannels;
    private final int outChannels;
    private final int timeEmbeddingChannels;
    private final int contextDim;
    private final List<Integer> skipChannels;

    public StableDiffusionUpBlock2D(
            ComputeBackend backend,
            int stageIndex,
            int hiddenChannels,
            int outChannels,
            List<Integer> skipChannels,
            int timeEmbeddingChannels,
            int attentionHeads,
            int contextDim,
            int transformerDepth,
            boolean crossAttention,
            boolean upsample,
            UNetAttentionFactory attentionFactory) {
        super(backend);
        if (stageIndex < 0 || hiddenChannels <= 0 || outChannels <= 0
                || timeEmbeddingChannels <= 0) {
            throw new IllegalArgumentException("stage index, channels, and time embedding dimensions must be valid");
        }
        Objects.requireNonNull(skipChannels, "skipChannels must not be null");
        if (skipChannels.isEmpty() || skipChannels.stream().anyMatch(c -> c == null || c <= 0)) {
            throw new IllegalArgumentException("skipChannels must contain positive channel counts");
        }
        if (hiddenChannels % 32 != 0 || outChannels % 32 != 0
                || skipChannels.stream().anyMatch(c -> c % 32 != 0)) {
            throw new IllegalArgumentException("ResNet input and output channels must be divisible by 32 for GroupNorm");
        }
        if (transformerDepth != 1) {
            throw new IllegalArgumentException("this block currently supports transformerDepth=1 only");
        }
        if (crossAttention) {
            if (attentionHeads <= 0 || contextDim <= 0 || outChannels % attentionHeads != 0) {
                throw new IllegalArgumentException("cross-attention requires positive heads and context dimension");
            }
            Objects.requireNonNull(attentionFactory, "attentionFactory must not be null");
        } else if (attentionHeads != 0 || contextDim != 0) {
            throw new IllegalArgumentException("ResNet-only blocks must use zero attention heads and context dimension");
        }

        this.hiddenChannels = hiddenChannels;
        this.outChannels = outChannels;
        this.timeEmbeddingChannels = timeEmbeddingChannels;
        this.contextDim = contextDim;
        this.skipChannels = List.copyOf(skipChannels);

        List<ResnetBlock2D> resnetModules = new ArrayList<>(skipChannels.size());
        List<UNetAttentionBlock> attentionModules = new ArrayList<>(crossAttention ? skipChannels.size() : 0);
        int currentHiddenChannels = hiddenChannels;
        for (int index = 0; index < skipChannels.size(); index++) {
            int resnetInputChannels = Math.addExact(currentHiddenChannels, skipChannels.get(index));
            ResnetBlock2D resnet = register("resnets." + index,
                    new ResnetBlock2D(backend, resnetInputChannels, outChannels, timeEmbeddingChannels));
            resnetModules.add(resnet);
            currentHiddenChannels = outChannels;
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
        this.upsampler = upsample ? register("upsamplers.0", new Upsampler(backend, outChannels)) : null;
    }

    @Override
    public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException(
                "StableDiffusionUpBlock2D requires encoder residual samples, timestep embedding, and optional context");
    }

    /**
     * @param residualSamples residuals in skip-stack pop order, one per ResNet
     */
    public Tensor forward(
            Tensor input, List<Tensor> residualSamples, Tensor timeEmbedding, Tensor context) {
        Objects.requireNonNull(residualSamples, "residualSamples must not be null");
        if (residualSamples.size() != resnets.size()) {
            throw new IllegalArgumentException("expected " + resnets.size()
                    + " residual samples but received " + residualSamples.size());
        }
        Objects.requireNonNull(input, "input must not be null");
        Objects.requireNonNull(timeEmbedding, "timeEmbedding must not be null");
        validateInputBackend(input);
        validateInputBackend(timeEmbedding);
        if (input.shape().rank() != 4 || input.shape().dim(1) != hiddenChannels) {
            throw new IllegalArgumentException("input must have NCHW shape with " + hiddenChannels + " channels");
        }
        if (timeEmbedding.shape().rank() != 2 || timeEmbedding.shape().dim(0) != input.shape().dim(0)
                || timeEmbedding.shape().dim(1) != timeEmbeddingChannels) {
            throw new IllegalArgumentException("timeEmbedding must have shape [N, timeEmbeddingChannels]");
        }
        if (!attentions.isEmpty()) {
            Objects.requireNonNull(context, "context is required by this cross-attention block");
            validateInputBackend(context);
            if (context.shape().rank() != 3 || context.shape().dim(0) != input.shape().dim(0)
                    || context.shape().dim(2) != contextDim) {
                throw new IllegalArgumentException("context must have shape [N, sequenceLength, contextDim]");
            }
        } else if (context != null) {
            throw new IllegalArgumentException("context supplied to a ResNet-only up block");
        }

        Tensor hidden = input;
        for (int index = 0; index < resnets.size(); index++) {
            Tensor skip = Objects.requireNonNull(residualSamples.get(index),
                    "residual sample " + index + " must not be null");
            validateInputBackend(skip);
            if (skip.shape().rank() != 4
                    || skip.shape().dim(0) != hidden.shape().dim(0)
                    || skip.shape().dim(1) != skipChannels.get(index)
                    || skip.shape().dim(2) != hidden.shape().dim(2)
                    || skip.shape().dim(3) != hidden.shape().dim(3)) {
                throw new IllegalArgumentException("residual sample " + index
                        + " must match batch/spatial dimensions and have " + skipChannels.get(index) + " channels");
            }
            hidden = TensorOps.cat(List.of(hidden, skip), 1);
            hidden = resnets.get(index).forward(hidden, timeEmbedding);
            if (!attentions.isEmpty()) {
                hidden = attentions.get(index).forward(hidden, context);
            }
        }
        return upsampler == null ? hidden : upsampler.forward(hidden);
    }

    public int hiddenChannels() { return hiddenChannels; }
    public int timeEmbeddingChannels() { return timeEmbeddingChannels; }
    public int contextDim() { return contextDim; }
    public List<Integer> skipChannels() { return skipChannels; }
    public int residualSampleCount() { return resnets.size(); }
    public int outChannels() { return outChannels; }
    public boolean hasCrossAttention() { return !attentions.isEmpty(); }
    public boolean hasUpsampler() { return upsampler != null; }

    private static final class Upsampler extends NNModule {
        private final Upsample2d resize;
        private final Conv2d convolution;

        private Upsampler(ComputeBackend backend, int channels) {
            super(backend);
            this.resize = new Upsample2d(backend, 2.0f);
            this.convolution = register("conv", new Conv2d(backend, channels, channels, 3, 1, 1));
        }

        @Override
        public Tensor forward(Tensor input) {
            return convolution.forward(resize.forward(input));
        }
    }
}
