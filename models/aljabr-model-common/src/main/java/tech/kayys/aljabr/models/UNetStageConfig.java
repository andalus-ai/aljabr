package tech.kayys.aljabr.models;
import java.util.Objects;
/** Immutable feature-stage dimensions and attention policy for a conditional 2D UNet. */
public final class UNetStageConfig {
    private final int channels;
    private final int residualBlocks;
    private final UNetAttentionConfig attention;
    public UNetStageConfig(int channels, Integer attentionHeads) { this(channels, attentionHeads, 1); }
    public UNetStageConfig(int channels, Integer attentionHeads, int residualBlocks) {
        this(channels, attentionHeads == null ? UNetAttentionConfig.disabled() : UNetAttentionConfig.afterEachResidual(attentionHeads), residualBlocks);
    }
    public UNetStageConfig(int channels, UNetAttentionConfig attention, int residualBlocks) {
        if (channels <= 0) throw new IllegalArgumentException("stage channels must be positive");
        if (channels % UNet2DConditionalConfig.NORMALIZATION_GROUPS != 0) throw new IllegalArgumentException("stage channels must be divisible by " + UNet2DConditionalConfig.NORMALIZATION_GROUPS);
        if (residualBlocks <= 0) throw new IllegalArgumentException("residualBlocks must be positive");
        this.channels = channels; this.residualBlocks = residualBlocks;
        this.attention = Objects.requireNonNull(attention, "attention config must not be null");
        if (attention.enabled() && channels % attention.heads() != 0) throw new IllegalArgumentException("stage channels must be divisible by attentionHeads");
    }
    public int channels() { return channels; }
    public int residualBlocks() { return residualBlocks; }
    public UNetAttentionConfig attention() { return attention; }
    public Integer attentionHeads() { return attention.heads(); }
    public boolean hasAttention() { return attention.enabled(); }
    public int attentionHeadDim() { if (!attention.enabled()) throw new IllegalStateException("attention is disabled for this stage"); return channels / attention.heads(); }
}