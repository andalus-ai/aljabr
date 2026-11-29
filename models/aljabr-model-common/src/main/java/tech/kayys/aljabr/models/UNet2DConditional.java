package tech.kayys.aljabr.models;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.nn.GroupNorm;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.Sequential;
import tech.kayys.aljabr.core.nn.Conv2d;
import tech.kayys.aljabr.core.nn.Downsample2d;
import tech.kayys.aljabr.core.nn.SiLU;

/**
 * Arbitrary-depth conditional 2D UNet composed from reusable resolution
 * stages.
 *
 * <p>Each configured stage contributes one encoder feature map and one
 * matching decoder skip. The model is a reusable topology scaffold; exact
 * checkpoint compatibility still requires a family-specific architecture
 * and weight mapper.</p>
 */
public class UNet2DConditional extends NNModule {

    private final UNet2DConditionalConfig config;
    private final Conv2d convIn;
    private final Sequential timeEmbedding;
    private final List<UNetEncoderBlock2D> encoderStages;
    private final List<Downsample2d> downsamplers;
    private final UNetMidBlock2D mid;
    private final List<UNetDecoderBlock2D> decoderStages;
    private final GroupNorm convNormOut;
    private final Conv2d convOut;

    /** @deprecated Use the constructor that accepts an explicit compute backend. */
    @Deprecated(since = "0.2.0", forRemoval = true)
    public UNet2DConditional(int inChannels, int outChannels, int tembDim, int contextDim) {
        this(null, UNet2DConditionalConfig.standard(inChannels, outChannels, tembDim, contextDim));
    }

    /** Preserves the original standard scaffold dimensions. */
    public UNet2DConditional(
            ComputeBackend backend, int inChannels, int outChannels, int tembDim, int contextDim) {
        this(backend, UNet2DConditionalConfig.standard(inChannels, outChannels, tembDim, contextDim));
    }

    public UNet2DConditional(ComputeBackend backend, UNet2DConditionalConfig config) {
        super(backend);
        this.config = Objects.requireNonNull(config, "config must not be null");

        int firstChannels = config.stages().getFirst().channels();
        int lastChannels = config.stages().getLast().channels();
        int timeDim = config.timeEmbeddingDim();

        this.convIn = register("conv_in",
                new Conv2d(backend, config.inChannels(), firstChannels, 3, 1, 1));
        this.timeEmbedding = register("time_embedding", new Sequential(
                backend,
                new Linear(backend, config.tembDim(), timeDim),
                new SiLU(backend),
                new Linear(backend, timeDim, timeDim)));

        List<UNetEncoderBlock2D> encoders = new ArrayList<>();
        List<Downsample2d> downsamples = new ArrayList<>();
        for (int index = 0; index < config.stages().size(); index++) {
            UNetStageConfig stage = config.stages().get(index);
            encoders.add(register("encoder_stage_" + index, new UNetEncoderBlock2D(
                    backend, stage.channels(), stage.channels(), timeDim,
                    stage.attentionHeads(), stage.hasAttention() ? stage.attentionHeadDim() : 1,
                    config.contextDim(), stage.residualBlocks(), config.attentionFactory())));
            if (index + 1 < config.stages().size()) {
                int nextChannels = config.stages().get(index + 1).channels();
                downsamples.add(register("downsample_" + index,
                        new Downsample2d(backend, stage.channels(), nextChannels)));
            }
        }
        this.encoderStages = List.copyOf(encoders);
        this.downsamplers = List.copyOf(downsamples);

        UNetMidBlockConfig midConfig = config.midBlock();
        this.mid = register("mid", new UNetMidBlock2D(
                backend, lastChannels, timeDim, midConfig.attentionHeads(),
                midConfig.hasAttention() ? midConfig.attentionHeadDim(lastChannels) : 1,
                config.contextDim(), midConfig.residualBlocks(), config.attentionFactory()));

        List<UNetDecoderBlock2D> decoders = new ArrayList<>();
        for (int index = config.stages().size() - 1; index >= 0; index--) {
            UNetStageConfig stage = config.stages().get(index);
            int outputChannels = index == 0
                    ? stage.channels()
                    : config.stages().get(index - 1).channels();
            decoders.add(register("decoder_stage_" + index, new UNetDecoderBlock2D(
                    backend, stage.channels(), stage.channels(), outputChannels, timeDim,
                    stage.attentionHeads(), stage.hasAttention() ? stage.attentionHeadDim() : 1,
                    config.contextDim(), Math.addExact(stage.residualBlocks(), 1), config.attentionFactory())));
        }
        this.decoderStages = List.copyOf(decoders);

        this.convNormOut = register("conv_norm_out",
                new GroupNorm(backend, UNet2DConditionalConfig.NORMALIZATION_GROUPS, firstChannels));
        this.convOut = register("conv_out",
                new Conv2d(backend, firstChannels, config.outChannels(), 3, 1, 1));
    }

    /**
     * Denoising forward pass.
     *
     * @param latents noisy latent image with shape [N, inChannels, H, W]
     * @param timestep timestep embedding input with shape [N, tembDim]
     * @param context optional conditioning with shape [N, sequenceLength, contextDim]
     * @return predicted noise with shape [N, outChannels, H, W]
     */
    public Tensor forward(Tensor latents, Tensor timestep, Tensor context) {
        Objects.requireNonNull(latents, "latents must not be null");
        Objects.requireNonNull(timestep, "timestep must not be null");
        validateInputBackend(latents);
        validateInputBackend(timestep);

        if (latents.shape().rank() != 4
                || latents.shape().dim(1) != config.inChannels()
                || latents.shape().dim(2) < minimumSpatialDimension()
                || latents.shape().dim(3) < minimumSpatialDimension()) {
            throw new IllegalArgumentException(
                    "latents must have shape [N, " + config.inChannels() + ", H, W] with H and W >= "
                            + minimumSpatialDimension());
        }
        if (timestep.shape().rank() != 2
                || timestep.shape().dim(0) != latents.shape().dim(0)
                || timestep.shape().dim(1) != config.tembDim()) {
            throw new IllegalArgumentException("timestep must have shape [N, " + config.tembDim() + "]");
        }
        if (context != null) {
            validateInputBackend(context);
            if (context.shape().rank() != 3
                    || context.shape().dim(0) != latents.shape().dim(0)
                    || context.shape().dim(2) != config.contextDim()) {
                throw new IllegalArgumentException(
                        "context must have shape [N, sequenceLength, " + config.contextDim() + "]");
            }
        }

        Tensor temb = timeEmbedding.forward(timestep);
        Tensor hidden = convIn.forward(latents);
        UNetSkipConnections skips = new UNetSkipConnections();

        for (int index = 0; index < encoderStages.size(); index++) {
            hidden = encoderStages.get(index).forward(hidden, temb, context);
            skips.push(hidden);
            if (index < downsamplers.size()) {
                hidden = downsamplers.get(index).forward(hidden);
            }
        }

        hidden = mid.forward(hidden, temb, context);
        for (UNetDecoderBlock2D decoder : decoderStages) {
            Tensor skip = skips.pop();
            hidden = decoder.forward(hidden, skip, temb, context);
        }
        skips.requireEmpty();

        hidden = convNormOut.forward(hidden).silu();
        return convOut.forward(hidden);
    }

    private int minimumSpatialDimension() {
        return 1 << (config.stages().size() - 1);
    }

    @Override
    public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException(
                "UNet2DConditional requires latents, timestep embeddings, and optional context");
    }

    public UNet2DConditionalConfig config() { return config; }
    public int inChannels() { return config.inChannels(); }
    public int outChannels() { return config.outChannels(); }
    public int tembDim() { return config.tembDim(); }
    public int contextDim() { return config.contextDim(); }
    public int stageCount() { return config.stages().size(); }
}
