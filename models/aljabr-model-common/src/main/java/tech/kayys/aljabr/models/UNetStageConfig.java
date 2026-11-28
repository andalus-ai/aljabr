package tech.kayys.aljabr.models;

/**
 * Immutable feature-stage dimensions for a conditional 2D UNet.
 *
 * @param channels feature width at this resolution
 * @param attentionHeads number of attention heads, or {@code null} to disable
 *                       spatial attention at this stage
 */
public record UNetStageConfig(int channels, Integer attentionHeads) {

    public UNetStageConfig {
        if (channels <= 0) {
            throw new IllegalArgumentException("stage channels must be positive");
        }
        if (channels % UNet2DConditionalConfig.NORMALIZATION_GROUPS != 0) {
            throw new IllegalArgumentException("stage channels must be divisible by "
                    + UNet2DConditionalConfig.NORMALIZATION_GROUPS);
        }
        if (attentionHeads != null) {
            if (attentionHeads <= 0) {
                throw new IllegalArgumentException("attentionHeads must be positive when attention is enabled");
            }
            if (channels % attentionHeads != 0) {
                throw new IllegalArgumentException("stage channels must be divisible by attentionHeads");
            }
        }
    }

    public int attentionHeadDim() {
        if (attentionHeads == null) {
            throw new IllegalStateException("attention is disabled for this stage");
        }
        return channels / attentionHeads;
    }

    public boolean hasAttention() {
        return attentionHeads != null;
    }
}
