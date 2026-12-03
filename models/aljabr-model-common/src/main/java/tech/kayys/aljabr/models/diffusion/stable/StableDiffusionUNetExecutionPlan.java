package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Immutable construction plan for a Stable Diffusion conditional UNet.
 *
 * <p>The plan is the single bridge between family configuration and block
 * construction: it resolves stage input/output widths, residual block
 * parameters, attention settings, sampler widths, and the exact skip tensor
 * consumed by each decoder ResNet. It contains no backend or tensor state.</p>
 *
 * <p>This is deliberately separate from the executable model so topology
 * validation can be performed before allocating modules or backend resources.</p>
 */
public final class StableDiffusionUNetExecutionPlan {

    private final StableDiffusionUNetConfig config;
    private final StableDiffusionUNetSkipPlan skipPlan;
    private final List<DownStagePlan> downStages;
    private final MidStagePlan midStage;
    private final List<UpStagePlan> upStages;

    private StableDiffusionUNetExecutionPlan(
            StableDiffusionUNetConfig config,
            StableDiffusionUNetSkipPlan skipPlan,
            List<DownStagePlan> downStages,
            MidStagePlan midStage,
            List<UpStagePlan> upStages) {
        this.config = config;
        this.skipPlan = skipPlan;
        this.downStages = List.copyOf(downStages);
        this.midStage = midStage;
        this.upStages = List.copyOf(upStages);
    }

    public static StableDiffusionUNetExecutionPlan from(StableDiffusionUNetConfig config) {
        Objects.requireNonNull(config, "config must not be null");
        StableDiffusionUNetSkipPlan skipPlan = StableDiffusionUNetSkipPlan.from(config);

        List<DownStagePlan> downPlans = new ArrayList<>();
        int previousChannels = config.blockOutChannels().getFirst();
        for (StableDiffusionUNetConfig.DownStage stage : config.downStages()) {
            int inputChannels = stage.index() == 0
                    ? config.blockOutChannels().getFirst()
                    : previousChannels;
            boolean crossAttention =
                    stage.type() == StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION;
            List<ResnetPlan> resnets = new ArrayList<>();
            int resnetInputChannels = inputChannels;
            for (int index = 0; index < stage.residualBlocks(); index++) {
                resnets.add(new ResnetPlan(index, resnetInputChannels, stage.channels(),
                        crossAttention, stage.transformerDepth(), stage.attentionHeads(),
                        crossAttention ? config.crossAttentionDim() : 0, null, 0));
                resnetInputChannels = stage.channels();
            }
            downPlans.add(new DownStagePlan(stage.index(), inputChannels, stage.channels(),
                    resnets, stage.hasDownsampler(),
                    stage.hasDownsampler() ? stage.channels() : 0,
                    stage.hasDownsampler() ? stage.channels() : 0));
            previousChannels = stage.channels();
        }

        StableDiffusionUNetConfig.MidBlock mid = config.midBlock();
        MidStagePlan midPlan = new MidStagePlan(mid.channels(), mid.residualBlocks(),
                mid.hasCrossAttention(), mid.transformerDepth(), mid.attentionHeads(),
                config.crossAttentionDim());

        List<UpStagePlan> upPlans = new ArrayList<>();
        int skipCursor = 0;
        for (StableDiffusionUNetConfig.UpStage stage : config.upStages()) {
            boolean crossAttention =
                    stage.type() == StableDiffusionUNetConfig.UpBlockType.CROSS_ATTENTION;
            List<ResnetPlan> resnets = new ArrayList<>();
            for (int index = 0; index < stage.residualBlocks(); index++) {
                StableDiffusionUNetSkipPlan.SkipConsumption skip =
                        skipPlan.consumed().get(skipCursor++);
                if (skip.upStageIndex() != stage.index() || skip.residualIndex() != index) {
                    throw new IllegalStateException("Skip ledger order does not match up stage "
                            + stage.index() + " residual " + index);
                }
                resnets.add(new ResnetPlan(index, skip.concatenatedInputChannels(),
                        stage.channels(), crossAttention, stage.transformerDepth(),
                        stage.attentionHeads(),
                        crossAttention ? config.crossAttentionDim() : 0,
                        skip.sourcePath(), skip.skipChannels()));
            }
            upPlans.add(new UpStagePlan(stage.index(), stage.sourceDownStageIndex(),
                    stage.channels(), resnets, stage.hasUpsampler(),
                    stage.hasUpsampler() ? stage.channels() : 0,
                    stage.hasUpsampler() ? stage.channels() : 0));
        }
        if (skipCursor != skipPlan.consumed().size()) {
            throw new IllegalStateException("Execution plan did not consume the complete UNet skip ledger");
        }

        return new StableDiffusionUNetExecutionPlan(config, skipPlan,
                downPlans, midPlan, upPlans);
    }

    public StableDiffusionUNetConfig config() { return config; }
    public StableDiffusionUNetSkipPlan skipPlan() { return skipPlan; }
    public List<DownStagePlan> downStages() { return downStages; }
    public MidStagePlan midStage() { return midStage; }
    public List<UpStagePlan> upStages() { return upStages; }

    public record DownStagePlan(
            int index, int inputChannels, int outputChannels,
            List<ResnetPlan> resnets, boolean hasDownsampler,
            int downsamplerInputChannels, int downsamplerOutputChannels) {
        public DownStagePlan {
            resnets = List.copyOf(Objects.requireNonNull(resnets, "resnets must not be null"));
            if (index < 0 || inputChannels <= 0 || outputChannels <= 0 || resnets.isEmpty()
                    || (hasDownsampler
                        ? downsamplerInputChannels <= 0 || downsamplerOutputChannels <= 0
                        : downsamplerInputChannels != 0 || downsamplerOutputChannels != 0)) {
                throw new IllegalArgumentException("invalid down-stage execution plan");
            }
        }
    }

    public record MidStagePlan(
            int channels, int residualBlocks, boolean hasCrossAttention,
            int transformerDepth, int attentionHeads, int contextDimension) {
        public MidStagePlan {
            if (channels <= 0 || residualBlocks <= 0 || transformerDepth <= 0
                    || attentionHeads <= 0 || contextDimension <= 0) {
                throw new IllegalArgumentException("invalid mid-stage execution plan");
            }
        }
    }

    public record UpStagePlan(
            int index, int sourceDownStageIndex, int outputChannels,
            List<ResnetPlan> resnets, boolean hasUpsampler,
            int upsamplerInputChannels, int upsamplerOutputChannels) {
        public UpStagePlan {
            resnets = List.copyOf(Objects.requireNonNull(resnets, "resnets must not be null"));
            if (index < 0 || sourceDownStageIndex < 0 || outputChannels <= 0 || resnets.isEmpty()
                    || (hasUpsampler
                        ? upsamplerInputChannels <= 0 || upsamplerOutputChannels <= 0
                        : upsamplerInputChannels != 0 || upsamplerOutputChannels != 0)) {
                throw new IllegalArgumentException("invalid up-stage execution plan");
            }
        }
    }

    /**
     * Shared ResNet construction parameters. A null skip source identifies a
     * down- or mid-path ResNet; decoder ResNets identify their exact skip source.
     */
    public record ResnetPlan(
            int index, int inputChannels, int outputChannels,
            boolean hasCrossAttention, int transformerDepth,
            int attentionHeads, int contextDimension,
            String skipSourcePath, int skipChannels) {
        public ResnetPlan {
            if (index < 0 || inputChannels <= 0 || outputChannels <= 0
                    || transformerDepth <= 0 || attentionHeads <= 0
                    || (hasCrossAttention ? contextDimension <= 0 : contextDimension != 0)
                    || (skipSourcePath == null ? skipChannels != 0
                        : skipSourcePath.isBlank() || skipChannels <= 0)) {
                throw new IllegalArgumentException("invalid ResNet execution plan");
            }
        }
    }
}
