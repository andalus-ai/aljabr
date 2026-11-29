package tech.kayys.aljabr.models;

import java.util.List;
import java.util.Objects;

/**
 * Immutable architecture configuration for an arbitrary-depth conditional
 * 2D UNet.
 *
 * <p>Each stage describes one spatial resolution. The model creates one
 * encoder block and one matching decoder block per stage, with learned
 * stride-2 downsampling between encoder stages and target-aligned nearest
 * neighbor upsampling in the decoder. Checkpoint-specific block counts,
 * tensor naming, timestep parameterization, and conditioning remain the
 * responsibility of the model-family adapter.</p>
 */
public final class UNet2DConditionalConfig {

    public static final int NORMALIZATION_GROUPS = 32;

    private final int inChannels;
    private final int outChannels;
    private final int tembDim;
    private final int contextDim;
    private final List<UNetStageConfig> stages;
    private final UNetAttentionFactory attentionFactory;
    private final UNetMidBlockConfig midBlock;

    /** Source-compatible constructor for the original two-resolution layout. */
    public UNet2DConditionalConfig(
            int inChannels, int outChannels, int tembDim, int contextDim,
            int baseChannels, int expandedChannels, int attentionHeads) {
        this(inChannels, outChannels, tembDim, contextDim, List.of(
                new UNetStageConfig(baseChannels, attentionHeads),
                new UNetStageConfig(expandedChannels, attentionHeads)));
    }

    /** Creates a topology using the default SpatialTransformer implementation. */
    public UNet2DConditionalConfig(
            int inChannels, int outChannels, int tembDim, int contextDim,
            List<UNetStageConfig> stages) {
        this(inChannels, outChannels, tembDim, contextDim, stages,
                UNetAttentionFactory.spatialTransformer(), null);
    }

    /**
     * Creates a topology with an explicit attention implementation provider.
     *
     * <p>The provider is a runtime construction strategy, not serialized
     * checkpoint metadata. It is invoked only for stages where attention is
     * enabled and its returned modules become owned children of those stages.</p>
     */
    public UNet2DConditionalConfig(
            int inChannels, int outChannels, int tembDim, int contextDim,
            List<UNetStageConfig> stages, UNetAttentionFactory attentionFactory) {
        this(inChannels, outChannels, tembDim, contextDim, stages, attentionFactory, null);
    }

    /**
     * Creates a topology with an independently configurable bottleneck.
     * A null midBlock retains one residual block and inherits final-stage attention.
     */
    public UNet2DConditionalConfig(
            int inChannels, int outChannels, int tembDim, int contextDim,
            List<UNetStageConfig> stages, UNetMidBlockConfig midBlock) {
        this(inChannels, outChannels, tembDim, contextDim, stages,
                UNetAttentionFactory.spatialTransformer(), midBlock);
    }

    /** Creates a topology with explicit attention construction and bottleneck policies. */
    public UNet2DConditionalConfig(
            int inChannels, int outChannels, int tembDim, int contextDim,
            List<UNetStageConfig> stages,
            UNetAttentionFactory attentionFactory,
            UNetMidBlockConfig midBlock) {
        if (inChannels <= 0 || outChannels <= 0 || tembDim <= 0 || contextDim <= 0) {
            throw new IllegalArgumentException("UNet dimensions must be positive");
        }
        if (Math.multiplyExact(tembDim, 4) <= 0) {
            throw new IllegalArgumentException("timestep embedding dimension is invalid");
        }
        Objects.requireNonNull(stages, "stages must not be null");
        if (stages.size() < 2) {
            throw new IllegalArgumentException("UNet topology requires at least two resolution stages");
        }
        this.inChannels = inChannels;
        this.outChannels = outChannels;
        this.tembDim = tembDim;
        this.contextDim = contextDim;
        this.stages = List.copyOf(stages);
        if (this.stages.stream().anyMatch(Objects::isNull)) {
            throw new IllegalArgumentException("stages must not contain null entries");
        }
        this.attentionFactory = Objects.requireNonNull(
                attentionFactory, "attentionFactory must not be null");
        this.midBlock = midBlock == null
                ? UNetMidBlockConfig.fromBottleneckStage(this.stages.getLast())
                : midBlock;
        this.midBlock.validateChannels(this.stages.getLast().channels());
    }

    /** Returns a copy of this topology using the supplied attention provider. */
    public UNet2DConditionalConfig withAttentionFactory(UNetAttentionFactory factory) {
        return new UNet2DConditionalConfig(
                inChannels, outChannels, tembDim, contextDim, stages, factory, midBlock);
    }

    /** Returns a copy of this topology with an independently configured bottleneck. */
    public UNet2DConditionalConfig withMidBlock(UNetMidBlockConfig midBlock) {
        return new UNet2DConditionalConfig(
                inChannels, outChannels, tembDim, contextDim, stages, attentionFactory, midBlock);
    }

    /** Standard two-resolution scaffold dimensions retained for compatibility. */
    public static UNet2DConditionalConfig standard(
            int inChannels, int outChannels, int tembDim, int contextDim) {
        return new UNet2DConditionalConfig(
                inChannels, outChannels, tembDim, contextDim, 320, 640, 8);
    }

    public int inChannels() { return inChannels; }
    public int outChannels() { return outChannels; }
    public int tembDim() { return tembDim; }
    public int contextDim() { return contextDim; }
    public List<UNetStageConfig> stages() { return stages; }
    public UNetAttentionFactory attentionFactory() { return attentionFactory; }
    public UNetMidBlockConfig midBlock() { return midBlock; }

    /** First-resolution width retained for existing callers. */
    public int baseChannels() { return stages.getFirst().channels(); }

    /** Second-resolution width retained for existing callers. */
    public int expandedChannels() { return stages.get(1).channels(); }

    /** First-stage head count retained for existing callers. */
    public int attentionHeads() {
        Integer heads = stages.getFirst().attentionHeads();
        if (heads == null) {
            throw new IllegalStateException("attention is disabled for the first stage");
        }
        return heads;
    }

    public int timeEmbeddingDim() {
        return Math.multiplyExact(tembDim, 4);
    }

    public int baseHeadDim() {
        return stages.getFirst().attentionHeadDim();
    }

    public int expandedHeadDim() {
        return stages.get(1).attentionHeadDim();
    }
}
