package tech.kayys.aljabr.models;

/** Immutable feature-stage dimensions for a conditional 2D UNet. */
public record UNetStageConfig(int channels, Integer attentionHeads, int residualBlocks) {
    public UNetStageConfig(int channels, Integer attentionHeads) {
        this(channels, attentionHeads, 1);
    }

    public UNetStageConfig {
        if (channels <= 0) throw new IllegalArgumentException("stage channels must be positive");
        if (channels % UNet2DConditionalConfig.NORMALIZATION_GROUPS != 0) {
            throw new IllegalArgumentException("stage channels must be divisible by "
                    + UNet2DConditionalConfig.NORMALIZATION_GROUPS);
        }
        if (residualBlocks <= 0) throw new IllegalArgumentException("residualBlocks must be positive");
        if (attentionHeads != null) {
            if (attentionHeads <= 0) throw new IllegalArgumentException("attentionHeads must be positive when attention is enabled");
            if (channels % attentionHeads != 0) throw new IllegalArgumentException("stage channels must be divisible by attentionHeads");
        }
    }

    public int attentionHeadDim() {
        if (attentionHeads == null) throw new IllegalStateException("attention is disabled for this stage");
        return channels / attentionHeads;
    }

    public boolean hasAttention() { return attentionHeads != null; }
}