package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Conv2d;
import tech.kayys.aljabr.core.nn.GroupNorm;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.models.UNetAttentionFactory;

/**
 * Constructs the reusable module graph for a Stable Diffusion conditional UNet.
 *
 * <p>The factory owns topology-driven assembly, not the implementations of
 * individual layers. The timestep embedding MLP is supplied by the caller so
 * checkpoint variants and custom time projections can share the same block
 * construction policy. Attention construction is likewise injected.</p>
 *
 * <p>The initial profile uses 3x3 input/output convolutions, the configured
 * GroupNorm epsilon, and the supported additive-time, depth-one block
 * implementations. It intentionally fails through the underlying block
 * constructors when a configuration requests unsupported transformer depth.</p>
 */
public final class StableDiffusionUNetFactory {

    private static final int CONV_KERNEL = 3;
    private static final int CONV_PADDING = 1;
    private static final float GROUP_NORM_EPSILON = 1.0e-5f;

    private StableDiffusionUNetFactory() {
    }

    /**
     * Builds a complete model-family module graph.
     *
     * @param backend backend shared by all created modules
     * @param config validated Stable Diffusion UNet family configuration
     * @param timeEmbedding caller-owned time embedding module; the returned
     *                      model registers and owns it
     * @param attentionFactory attention implementation factory
     */
    public static StableDiffusionUNet2DConditionModel create(
            ComputeBackend backend,
            StableDiffusionUNetConfig config,
            NNModule timeEmbedding,
            UNetAttentionFactory attentionFactory) {
        Objects.requireNonNull(config, "config must not be null");
        Objects.requireNonNull(timeEmbedding, "timeEmbedding must not be null");
        Objects.requireNonNull(attentionFactory, "attentionFactory must not be null");
        if (config.normNumGroups() != 32) {
            throw new IllegalArgumentException(
                    "the current Stable Diffusion ResNet implementation requires normNumGroups=32");
        }

        StableDiffusionUNetExecutionPlan executionPlan =
                StableDiffusionUNetExecutionPlan.from(config);
        int firstChannels = config.blockOutChannels().getFirst();
        Conv2d inputProjection = new Conv2d(
                backend, config.inChannels(), firstChannels, CONV_KERNEL, 1, CONV_PADDING);

        List<StableDiffusionDownBlock2D> downBlocks = createDownBlocks(
                backend, config, executionPlan, attentionFactory);
        StableDiffusionMidBlock2D midBlock = createMidBlock(
                backend, config, executionPlan, attentionFactory);
        List<StableDiffusionUpBlock2D> upBlocks = createUpBlocks(
                backend, config, executionPlan, attentionFactory);

        int finalChannels = config.blockOutChannels().getFirst();
        GroupNorm outputNorm = new GroupNorm(
                backend, config.normNumGroups(), finalChannels,
                GROUP_NORM_EPSILON, true);
        Conv2d outputProjection = new Conv2d(
                backend, finalChannels, config.outChannels(), CONV_KERNEL, 1, CONV_PADDING);

        return new StableDiffusionUNet2DConditionModel(
                backend, config, inputProjection, timeEmbedding, downBlocks,
                midBlock, upBlocks, outputNorm, outputProjection);
    }

    /**
     * Builds a model using Aljabr's canonical two-layer timestep embedding MLP.
     * The caller still supplies the sinusoidal timestep projection as the
     * model's timestep input; backend-specific sinusoidal projection is kept
     * separate from this trainable checkpoint-aligned MLP.
     */
    public static StableDiffusionUNet2DConditionModel createWithTimestepEmbedding(
            ComputeBackend backend,
            StableDiffusionUNetConfig config,
            UNetAttentionFactory attentionFactory) {
        Objects.requireNonNull(backend, "backend must not be null");
        Objects.requireNonNull(config, "config must not be null");
        NNModule timestepEmbedding = new StableDiffusionTimestepEmbedding(
                backend, config.blockOutChannels().getFirst(), config.timeEmbeddingDim());
        return create(backend, config, timestepEmbedding, attentionFactory);
    }

    private static List<StableDiffusionDownBlock2D> createDownBlocks(
            ComputeBackend backend,
            StableDiffusionUNetConfig config,
            StableDiffusionUNetExecutionPlan executionPlan,
            UNetAttentionFactory attentionFactory) {
        List<StableDiffusionDownBlock2D> blocks =
                new ArrayList<>(executionPlan.downStages().size());
        for (StableDiffusionUNetExecutionPlan.DownStagePlan plan : executionPlan.downStages()) {
            StableDiffusionUNetConfig.DownStage stage = config.downStages().get(plan.index());
            StableDiffusionUNetExecutionPlan.ResnetPlan firstResnet = plan.resnets().getFirst();
            boolean crossAttention = firstResnet.hasCrossAttention();
            blocks.add(new StableDiffusionDownBlock2D(
                    backend, plan.index(), plan.inputChannels(), plan.outputChannels(),
                    plan.resnets().size(), config.timeEmbeddingDim(),
                    crossAttention ? firstResnet.attentionHeads() : 0,
                    crossAttention ? firstResnet.contextDimension() : 0,
                    firstResnet.transformerDepth(), crossAttention,
                    plan.hasDownsampler(), crossAttention ? attentionFactory : null));
        }
        return List.copyOf(blocks);
    }

    private static StableDiffusionMidBlock2D createMidBlock(
            ComputeBackend backend,
            StableDiffusionUNetConfig config,
            StableDiffusionUNetExecutionPlan executionPlan,
            UNetAttentionFactory attentionFactory) {
        StableDiffusionUNetExecutionPlan.MidStagePlan mid = executionPlan.midStage();
        return new StableDiffusionMidBlock2D(
                backend, mid.channels(), config.timeEmbeddingDim(),
                mid.attentionHeads(), mid.contextDimension(),
                mid.transformerDepth(), mid.residualBlocks() - 1, attentionFactory);
    }

    private static List<StableDiffusionUpBlock2D> createUpBlocks(
            ComputeBackend backend,
            StableDiffusionUNetConfig config,
            StableDiffusionUNetExecutionPlan executionPlan,
            UNetAttentionFactory attentionFactory) {
        List<StableDiffusionUpBlock2D> blocks =
                new ArrayList<>(executionPlan.upStages().size());
        int hiddenChannels = executionPlan.midStage().channels();

        for (StableDiffusionUNetExecutionPlan.UpStagePlan plan : executionPlan.upStages()) {
            StableDiffusionUNetConfig.UpStage stage = config.upStages().get(plan.index());
            StableDiffusionUNetExecutionPlan.ResnetPlan firstResnet = plan.resnets().getFirst();
            boolean crossAttention = firstResnet.hasCrossAttention();
            List<Integer> skipChannels = plan.resnets().stream()
                    .map(StableDiffusionUNetExecutionPlan.ResnetPlan::skipChannels)
                    .toList();
            blocks.add(new StableDiffusionUpBlock2D(
                    backend, plan.index(), hiddenChannels, plan.outputChannels(),
                    skipChannels, config.timeEmbeddingDim(),
                    crossAttention ? firstResnet.attentionHeads() : 0,
                    crossAttention ? firstResnet.contextDimension() : 0,
                    firstResnet.transformerDepth(), crossAttention,
                    plan.hasUpsampler(), crossAttention ? attentionFactory : null));
            hiddenChannels = plan.outputChannels();
        }
        return List.copyOf(blocks);
    }
}
