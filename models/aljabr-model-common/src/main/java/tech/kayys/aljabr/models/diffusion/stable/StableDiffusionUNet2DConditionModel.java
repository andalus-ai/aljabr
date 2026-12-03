package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.GroupNorm;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.UNetSkipConnections;

/**
 * Executable composition boundary for a Diffusers-style Stable Diffusion
 * {@code UNet2DConditionModel}.
 *
 * <p>The model owns the family topology and skip-stack orchestration while
 * accepting its input projection, timestep embedding, output normalization,
 * and output projection as reusable modules. Down, mid, and up blocks retain
 * their own implementation and Diffusers-compatible child namespaces.</p>
 *
 * <p>This class does not claim that an arbitrary set of injected modules is
 * checkpoint-compatible. Callers must construct those modules from the same
 * validated family configuration and use the corresponding checkpoint
 * mappers. Timestep input is the sinusoidal projection consumed by the
 * configured time-embedding MLP; conditioning is a prepared context tensor.</p>
 *
 * <p>Intermediate tensors are borrowed from the forward graph. This class
 * does not close or otherwise assume ownership of tensor storage.</p>
 */
public final class StableDiffusionUNet2DConditionModel extends NNModule {

    private final StableDiffusionUNetConfig config;
    private final NNModule inputProjection;
    private final NNModule timeEmbedding;
    private final List<StableDiffusionDownBlock2D> downBlocks;
    private final StableDiffusionMidBlock2D midBlock;
    private final List<StableDiffusionUpBlock2D> upBlocks;
    private final GroupNorm outputNorm;
    private final NNModule outputProjection;
    private final StableDiffusionUNetSkipPlan skipPlan;

    public StableDiffusionUNet2DConditionModel(
            ComputeBackend backend,
            StableDiffusionUNetConfig config,
            NNModule inputProjection,
            NNModule timeEmbedding,
            List<StableDiffusionDownBlock2D> downBlocks,
            StableDiffusionMidBlock2D midBlock,
            List<StableDiffusionUpBlock2D> upBlocks,
            GroupNorm outputNorm,
            NNModule outputProjection) {
        super(backend);
        this.config = Objects.requireNonNull(config, "config must not be null");
        this.inputProjection = register("conv_in",
                Objects.requireNonNull(inputProjection, "inputProjection must not be null"));
        this.timeEmbedding = register("time_embedding",
                Objects.requireNonNull(timeEmbedding, "timeEmbedding must not be null"));
        this.downBlocks = registerDownBlocks(downBlocks, config);
        this.midBlock = register("mid_block",
                Objects.requireNonNull(midBlock, "midBlock must not be null"));
        this.upBlocks = registerUpBlocks(upBlocks, config);
        this.outputNorm = register("conv_norm_out",
                Objects.requireNonNull(outputNorm, "outputNorm must not be null"));
        this.outputProjection = register("conv_out",
                Objects.requireNonNull(outputProjection, "outputProjection must not be null"));
        this.skipPlan = StableDiffusionUNetSkipPlan.from(config);
        validateBlockTopology(config, this.downBlocks, this.midBlock, this.upBlocks);
    }

    private List<StableDiffusionDownBlock2D> registerDownBlocks(
            List<StableDiffusionDownBlock2D> blocks, StableDiffusionUNetConfig config) {
        Objects.requireNonNull(blocks, "downBlocks must not be null");
        if (blocks.size() != config.stageCount()) {
            throw new IllegalArgumentException("expected " + config.stageCount()
                    + " down blocks but received " + blocks.size());
        }
        List<StableDiffusionDownBlock2D> registered = new ArrayList<>(blocks.size());
        for (int index = 0; index < blocks.size(); index++) {
            registered.add(register("down_blocks." + index,
                    Objects.requireNonNull(blocks.get(index), "down block " + index + " must not be null")));
        }
        return List.copyOf(registered);
    }

    private List<StableDiffusionUpBlock2D> registerUpBlocks(
            List<StableDiffusionUpBlock2D> blocks, StableDiffusionUNetConfig config) {
        Objects.requireNonNull(blocks, "upBlocks must not be null");
        if (blocks.size() != config.stageCount()) {
            throw new IllegalArgumentException("expected " + config.stageCount()
                    + " up blocks but received " + blocks.size());
        }
        List<StableDiffusionUpBlock2D> registered = new ArrayList<>(blocks.size());
        for (int index = 0; index < blocks.size(); index++) {
            registered.add(register("up_blocks." + index,
                    Objects.requireNonNull(blocks.get(index), "up block " + index + " must not be null")));
        }
        return List.copyOf(registered);
    }

    private static void validateBlockTopology(
            StableDiffusionUNetConfig config,
            List<StableDiffusionDownBlock2D> downBlocks,
            StableDiffusionMidBlock2D midBlock,
            List<StableDiffusionUpBlock2D> upBlocks) {
        List<StableDiffusionUNetConfig.DownStage> downStages = config.downStages();
        for (int index = 0; index < downStages.size(); index++) {
            StableDiffusionUNetConfig.DownStage stage = downStages.get(index);
            StableDiffusionDownBlock2D block = downBlocks.get(index);
            if (block.inChannels() != (index == 0
                    ? config.blockOutChannels().getFirst()
                    : config.blockOutChannels().get(index - 1))
                    || block.outChannels() != stage.channels()
                    || block.timeEmbeddingChannels() != config.timeEmbeddingDim()
                    || (stage.type() == StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION
                            && block.contextDim() != config.crossAttentionDim())
                    || block.residualSampleCount() != stage.residualBlocks()
                            + (stage.hasDownsampler() ? 1 : 0)
                    || block.hasDownsampler() != stage.hasDownsampler()
                    || block.hasCrossAttention()
                            != (stage.type() == StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION)) {
                throw new IllegalArgumentException("down block " + index
                        + " does not match the Stable Diffusion family configuration");
            }
        }
        StableDiffusionUNetConfig.MidBlock mid = config.midBlock();
        if (midBlock.channels() != mid.channels()
                || midBlock.timeEmbeddingChannels() != config.timeEmbeddingDim()
                || midBlock.contextDim() != config.crossAttentionDim()
                || midBlock.resnetCount() != mid.residualBlocks()
                || midBlock.attentionResnetPairCount() != mid.residualBlocks() - 1) {
            throw new IllegalArgumentException("mid block does not match the Stable Diffusion family configuration");
        }
        List<StableDiffusionUNetConfig.UpStage> upStages = config.upStages();
        StableDiffusionUNetSkipPlan plan = StableDiffusionUNetSkipPlan.from(config);
        int cursor = 0;
        for (int index = 0; index < upStages.size(); index++) {
            StableDiffusionUNetConfig.UpStage stage = upStages.get(index);
            StableDiffusionUpBlock2D block = upBlocks.get(index);
            int residualCount = stage.residualBlocks();
            List<Integer> expectedSkipChannels = plan.consumed().subList(cursor, cursor + residualCount)
                    .stream().map(StableDiffusionUNetSkipPlan.SkipConsumption::skipChannels).toList();
            int expectedHiddenChannels = index == 0
                    ? config.blockOutChannels().getLast()
                    : config.blockOutChannels().get(config.stageCount() - index);
            if (block.hiddenChannels() != expectedHiddenChannels
                    || !block.skipChannels().equals(expectedSkipChannels)
                    || block.residualSampleCount() != residualCount
                    || block.outChannels() != stage.channels()
                    || block.timeEmbeddingChannels() != config.timeEmbeddingDim()
                    || (stage.type() == StableDiffusionUNetConfig.UpBlockType.CROSS_ATTENTION
                            && block.contextDim() != config.crossAttentionDim())
                    || block.hasUpsampler() != stage.hasUpsampler()
                    || block.hasCrossAttention()
                            != (stage.type() == StableDiffusionUNetConfig.UpBlockType.CROSS_ATTENTION)) {
                throw new IllegalArgumentException("up block " + index
                        + " does not match the Stable Diffusion family configuration");
            }
            cursor += residualCount;
        }
        if (cursor != plan.skipTensorCount()) {
            throw new IllegalArgumentException("up path consumes " + cursor + " skip tensors, but down path produces "
                    + plan.skipTensorCount());
        }
    }

    /**
     * Runs the complete conditional UNet forward pass.
     *
     * @param sample noisy latent tensor [N, inChannels, H, W]
     * @param timestep sinusoidal timestep projection [N, first block channels]
     * @param context prepared conditioning [N, sequenceLength, crossAttentionDim]
     * @return predicted noise [N, outChannels, H, W]
     */
    public Tensor forward(Tensor sample, Tensor timestep, Tensor context) {
        Objects.requireNonNull(sample, "sample must not be null");
        Objects.requireNonNull(timestep, "timestep must not be null");
        Objects.requireNonNull(context, "context must not be null");
        validateInputBackend(sample);
        validateInputBackend(timestep);
        validateInputBackend(context);

        int firstChannels = config.blockOutChannels().getFirst();
        if (sample.shape().rank() != 4 || sample.shape().dim(1) != config.inChannels()) {
            throw new IllegalArgumentException("sample must have NCHW shape with "
                    + config.inChannels() + " input channels");
        }
        int spatialDivisor = minimumSpatialDimension();
        if (sample.shape().dim(2) < spatialDivisor || sample.shape().dim(3) < spatialDivisor
                || sample.shape().dim(2) % spatialDivisor != 0
                || sample.shape().dim(3) % spatialDivisor != 0) {
            throw new IllegalArgumentException("sample height and width must be positive multiples of "
                    + spatialDivisor + " for the configured down/up sampling stages");
        }
        if (timestep.shape().rank() != 2 || timestep.shape().dim(0) != sample.shape().dim(0)
                || timestep.shape().dim(1) != firstChannels) {
            throw new IllegalArgumentException("timestep must have shape [N, " + firstChannels + "]");
        }
        if (context.shape().rank() != 3 || context.shape().dim(0) != sample.shape().dim(0)
                || context.shape().dim(2) != config.crossAttentionDim()) {
            throw new IllegalArgumentException("context must have shape [N, sequenceLength, "
                    + config.crossAttentionDim() + "]");
        }

        Tensor temb = Objects.requireNonNull(timeEmbedding.forward(timestep),
                "time embedding module returned null");
        if (temb.shape().rank() != 2 || temb.shape().dim(0) != sample.shape().dim(0)
                || temb.shape().dim(1) != config.timeEmbeddingDim()) {
            throw new IllegalStateException("time embedding module must return [N, "
                    + config.timeEmbeddingDim() + "]");
        }

        Tensor hidden = inputProjection.forward(sample);
        requireFeatureShape(hidden, sample.shape().dim(0), firstChannels, "conv_in");
        requireSpatialShape(hidden, sample.shape().dim(2), sample.shape().dim(3), "conv_in");
        UNetSkipConnections skips = new UNetSkipConnections();
        skips.push(hidden);

        for (int index = 0; index < downBlocks.size(); index++) {
            StableDiffusionDownBlock2D.Output output =
                    downBlocks.get(index).forward(hidden, temb, contextForDownBlock(index, context));
            hidden = output.hidden();
            StableDiffusionUNetConfig.DownStage stage = config.downStages().get(index);
            requireFeatureShape(hidden, sample.shape().dim(0), stage.channels(), "down_blocks." + index);
            int downDivisor = 1 << Math.min(index + 1, config.stageCount() - 1);
            requireSpatialShape(hidden, sample.shape().dim(2) / downDivisor,
                    sample.shape().dim(3) / downDivisor, "down_blocks." + index);
            List<Tensor> residuals = output.residualSamples();
            int expected = config.downStages().get(index).residualBlocks()
                    + (config.downStages().get(index).hasDownsampler() ? 1 : 0);
            if (residuals.size() != expected) {
                throw new IllegalStateException("down block " + index + " returned " + residuals.size()
                        + " residuals; expected " + expected);
            }
            residuals.forEach(skips::push);
        }
        if (skips.size() != skipPlan.skipTensorCount()) {
            throw new IllegalStateException("down path produced " + skips.size()
                    + " skip tensors; expected " + skipPlan.skipTensorCount());
        }

        hidden = midBlock.forward(hidden, temb, context);
        requireFeatureShape(hidden, sample.shape().dim(0), config.blockOutChannels().getLast(), "mid_block");
        requireSpatialShape(hidden, sample.shape().dim(2) / spatialDivisor,
                sample.shape().dim(3) / spatialDivisor, "mid_block");
        for (int index = 0; index < upBlocks.size(); index++) {
            StableDiffusionUpBlock2D block = upBlocks.get(index);
            List<Tensor> residuals = new ArrayList<>(block.residualSampleCount());
            for (int residual = 0; residual < block.residualSampleCount(); residual++) {
                residuals.add(skips.pop());
            }
            hidden = block.forward(hidden, residuals, temb, contextForUpBlock(index, context));
            StableDiffusionUNetConfig.UpStage stage = config.upStages().get(index);
            requireFeatureShape(hidden, sample.shape().dim(0), stage.channels(), "up_blocks." + index);
            int upDivisor = 1 << Math.max(0, config.stageCount() - index - 2);
            requireSpatialShape(hidden, sample.shape().dim(2) / upDivisor,
                    sample.shape().dim(3) / upDivisor, "up_blocks." + index);
        }
        skips.requireEmpty();

        hidden = outputNorm.forward(hidden).silu();
        Tensor result = outputProjection.forward(hidden);
        if (result.shape().rank() != 4 || result.shape().dim(0) != sample.shape().dim(0)
                || result.shape().dim(1) != config.outChannels()
                || result.shape().dim(2) != sample.shape().dim(2)
                || result.shape().dim(3) != sample.shape().dim(3)) {
            throw new IllegalStateException("output projection must return [N, " + config.outChannels()
                    + ", H, W] matching the input spatial dimensions");
        }
        return result;
    }

    /**
     * Runs the conditional UNet from raw scheduler timestep values.
     *
     * <p>The supplied projection module must use the same backend and produce
     * the configured first-block channel width. The temporary projected
     * tensor is owned and released by this method; the sample, timestep
     * values, context, and projection module remain caller-owned.</p>
     */
    public Tensor forwardWithTimestepValues(
            Tensor sample,
            Tensor timestepValues,
            Tensor context,
            StableDiffusionSinusoidalTimestepProjection timestepProjection) {
        Objects.requireNonNull(timestepProjection, "timestepProjection must not be null");
        if (timestepProjection.computeBackend() != computeBackend()) {
            throw new IllegalArgumentException("timestep projection must use the UNet compute backend");
        }
        Tensor projected = timestepProjection.forward(timestepValues);
        try {
            return forward(sample, projected, context);
        } finally {
            projected.release();
        }
    }

    private Tensor contextForDownBlock(int index, Tensor context) {
        return config.downStages().get(index).type() == StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION
                ? context : null;
    }

    private Tensor contextForUpBlock(int index, Tensor context) {
        return config.upStages().get(index).type() == StableDiffusionUNetConfig.UpBlockType.CROSS_ATTENTION
                ? context : null;
    }

    private int minimumSpatialDimension() {
        return 1 << (config.stageCount() - 1);
    }

    private static void requireSpatialShape(Tensor tensor, long height, long width, String module) {
        if (tensor.shape().dim(2) != height || tensor.shape().dim(3) != width) {
            throw new IllegalStateException(module + " must return spatial dimensions [" + height + ", "
                    + width + "] but returned [" + tensor.shape().dim(2) + ", " + tensor.shape().dim(3) + "]");
        }
    }

    private static void requireFeatureShape(Tensor tensor, long batch, int channels, String module) {
        Objects.requireNonNull(tensor, module + " returned null");
        if (tensor.shape().rank() != 4 || tensor.shape().dim(0) != batch
                || tensor.shape().dim(1) != channels) {
            throw new IllegalStateException(module + " must return NCHW features with " + channels + " channels");
        }
    }

    @Override
    public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException(
                "StableDiffusionUNet2DConditionModel requires sample, timestep, and conditioning context");
    }

    public StableDiffusionUNetConfig config() { return config; }
    public StableDiffusionUNetSkipPlan skipPlan() { return skipPlan; }
    public int downBlockCount() { return downBlocks.size(); }
    public int upBlockCount() { return upBlocks.size(); }
}
