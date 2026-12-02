package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Immutable family configuration for the conventional Diffusers
 * {@code UNet2DConditionModel} topology used by Stable Diffusion 1.x/2.x.
 *
 * <p>This is a model-family contract, not a generic UNet configuration. It
 * captures the ordered down/mid/up block layout, residual depth, attention
 * policy, and dimensions needed to construct a checkpoint-aligned model.
 * The current generic {@code UNet2DConditional} is not implicitly treated as
 * compatible with this topology.</p>
 */
public final class StableDiffusionUNetConfig {

    public enum DownBlockType { CROSS_ATTENTION, RESNET_ONLY }
    public enum UpBlockType { CROSS_ATTENTION, RESNET_ONLY }

    /** The currently supported ResNet timestep injection variant. */
    public enum ResnetTimeScaleShift { ADDITIVE }

    private final int inChannels;
    private final int outChannels;
    private final List<Integer> blockOutChannels;
    private final List<DownBlockType> downBlockTypes;
    private final List<Integer> layersPerBlock;
    private final List<Integer> transformerLayersPerBlock;
    private final List<Integer> attentionHeads;
    private final int crossAttentionDim;
    private final int normNumGroups;
    private final int timeEmbeddingDim;
    private final int midTransformerDepth;

    public StableDiffusionUNetConfig(
            int inChannels,
            int outChannels,
            List<Integer> blockOutChannels,
            List<DownBlockType> downBlockTypes,
            List<Integer> layersPerBlock,
            List<Integer> transformerLayersPerBlock,
            List<Integer> attentionHeads,
            int crossAttentionDim,
            int normNumGroups,
            int timeEmbeddingDim,
            int midTransformerDepth,
            ResnetTimeScaleShift resnetTimeScaleShift) {
        if (inChannels <= 0 || outChannels <= 0 || crossAttentionDim <= 0
                || normNumGroups <= 0 || timeEmbeddingDim <= 0 || midTransformerDepth <= 0) {
            throw new IllegalArgumentException("Stable Diffusion UNet dimensions must be positive");
        }
        this.blockOutChannels = positiveList(blockOutChannels, "blockOutChannels");
        int stageCount = this.blockOutChannels.size();
        if (stageCount < 2) {
            throw new IllegalArgumentException("Stable Diffusion UNet requires at least two resolution stages");
        }
        this.downBlockTypes = immutableList(downBlockTypes, "downBlockTypes", stageCount);
        this.layersPerBlock = positiveList(layersPerBlock, "layersPerBlock", stageCount);
        this.transformerLayersPerBlock =
                positiveList(transformerLayersPerBlock, "transformerLayersPerBlock", stageCount);
        this.attentionHeads = positiveList(attentionHeads, "attentionHeads", stageCount);
        this.inChannels = inChannels;
        this.outChannels = outChannels;
        this.crossAttentionDim = crossAttentionDim;
        this.normNumGroups = normNumGroups;
        this.timeEmbeddingDim = timeEmbeddingDim;
        this.midTransformerDepth = midTransformerDepth;

        if (resnetTimeScaleShift != ResnetTimeScaleShift.ADDITIVE) {
            throw new IllegalArgumentException(
                    "Only additive ResNet timestep injection is supported by this Stable Diffusion family adapter");
        }
        for (int i = 0; i < stageCount; i++) {
            int channels = this.blockOutChannels.get(i);
            if (channels % normNumGroups != 0) {
                throw new IllegalArgumentException("blockOutChannels[" + i
                        + "] must be divisible by normNumGroups");
            }
            if (channels % this.attentionHeads.get(i) != 0) {
                throw new IllegalArgumentException("blockOutChannels[" + i
                        + "] must be divisible by attentionHeads[" + i + "]");
            }
        }
        if (this.downBlockTypes.stream().noneMatch(type -> type == DownBlockType.CROSS_ATTENTION)) {
            throw new IllegalArgumentException("Stable Diffusion conditional UNet requires at least one cross-attention down block");
        }
    }

    /** Canonical four-stage Stable Diffusion 1.x UNet dimensions. */
    public static StableDiffusionUNetConfig stableDiffusionV1() {
        return standard(768);
    }

    /** Canonical four-stage Stable Diffusion 2.x UNet dimensions. */
    public static StableDiffusionUNetConfig stableDiffusionV2() {
        return standard(1024);
    }

    private static StableDiffusionUNetConfig standard(int crossAttentionDim) {
        return new StableDiffusionUNetConfig(
                4, 4,
                List.of(320, 640, 1280, 1280),
                List.of(DownBlockType.CROSS_ATTENTION, DownBlockType.CROSS_ATTENTION,
                        DownBlockType.CROSS_ATTENTION, DownBlockType.RESNET_ONLY),
                List.of(2, 2, 2, 2),
                List.of(1, 1, 1, 1),
                List.of(8, 8, 8, 8),
                crossAttentionDim, 32, 1280, 1, ResnetTimeScaleShift.ADDITIVE);
    }

    /**
     * Produces the ordered down path. Each stage except the last owns one
     * downsampler, matching the Diffusers down-block hierarchy.
     */
    public List<DownStage> downStages() {
        List<DownStage> result = new ArrayList<>(blockOutChannels.size());
        for (int i = 0; i < blockOutChannels.size(); i++) {
            result.add(new DownStage(i, blockOutChannels.get(i), downBlockTypes.get(i),
                    layersPerBlock.get(i), transformerLayersPerBlock.get(i),
                    attentionHeads.get(i), i < blockOutChannels.size() - 1));
        }
        return List.copyOf(result);
    }

    /**
     * Produces the up path in reverse resolution order. Diffusers uses one
     * additional residual block per up stage to consume the accumulated skips.
     */
    public List<UpStage> upStages() {
        List<UpStage> result = new ArrayList<>(blockOutChannels.size());
        for (int upIndex = 0; upIndex < blockOutChannels.size(); upIndex++) {
            int downIndex = blockOutChannels.size() - 1 - upIndex;
            UpBlockType type = downBlockTypes.get(downIndex) == DownBlockType.CROSS_ATTENTION
                    ? UpBlockType.CROSS_ATTENTION : UpBlockType.RESNET_ONLY;
            result.add(new UpStage(upIndex, downIndex, blockOutChannels.get(downIndex), type,
                    Math.addExact(layersPerBlock.get(downIndex), 1),
                    transformerLayersPerBlock.get(downIndex), attentionHeads.get(downIndex),
                    downIndex > 0));
        }
        return List.copyOf(result);
    }

    public MidBlock midBlock() {
        return new MidBlock(blockOutChannels.getLast(), 2, true, midTransformerDepth,
                attentionHeads.getLast());
    }

    private static List<Integer> positiveList(List<Integer> values, String name) {
        Objects.requireNonNull(values, name + " must not be null");
        if (values.isEmpty() || values.stream().anyMatch(value -> value == null || value <= 0)) {
            throw new IllegalArgumentException(name + " must contain positive values");
        }
        return List.copyOf(values);
    }

    private static List<Integer> positiveList(List<Integer> values, String name, int expectedSize) {
        List<Integer> copy = positiveList(values, name);
        if (copy.size() != expectedSize) {
            throw new IllegalArgumentException(name + " must contain exactly " + expectedSize + " entries");
        }
        return copy;
    }

    private static <T> List<T> immutableList(List<T> values, String name, int expectedSize) {
        Objects.requireNonNull(values, name + " must not be null");
        if (values.size() != expectedSize || values.stream().anyMatch(Objects::isNull)) {
            throw new IllegalArgumentException(name + " must contain exactly " + expectedSize + " non-null entries");
        }
        return List.copyOf(values);
    }

    public int inChannels() { return inChannels; }
    public int outChannels() { return outChannels; }
    public List<Integer> blockOutChannels() { return blockOutChannels; }
    public List<DownBlockType> downBlockTypes() { return downBlockTypes; }
    public List<Integer> layersPerBlock() { return layersPerBlock; }
    public List<Integer> transformerLayersPerBlock() { return transformerLayersPerBlock; }
    public List<Integer> attentionHeads() { return attentionHeads; }
    public int crossAttentionDim() { return crossAttentionDim; }
    public int normNumGroups() { return normNumGroups; }
    public int timeEmbeddingDim() { return timeEmbeddingDim; }
    public int midTransformerDepth() { return midTransformerDepth; }
    public int stageCount() { return blockOutChannels.size(); }

    public record DownStage(
            int index, int channels, DownBlockType type, int residualBlocks,
            int transformerDepth, int attentionHeads, boolean hasDownsampler) { }

    public record UpStage(
            int index, int sourceDownStageIndex, int channels, UpBlockType type,
            int residualBlocks, int transformerDepth, int attentionHeads,
            boolean hasUpsampler) { }

    public record MidBlock(
            int channels, int residualBlocks, boolean hasCrossAttention,
            int transformerDepth, int attentionHeads) { }
}
