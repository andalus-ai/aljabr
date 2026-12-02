package tech.kayys.aljabr.models.diffusion.stable;

/**
 * Architecture settings for a sequential Stable Diffusion-style transformer.
 *
 * <p>This describes the sequence-level transformer stack. Spatial channels,
 * normalization groups and convolutional projections belong to the enclosing
 * spatial transformer / UNet configuration.</p>
 */
public record StableDiffusionTransformerConfig(
        int attentionHeads,
        int attentionHeadDim,
        int contextDim,
        int transformerDepth) {

    public StableDiffusionTransformerConfig {
        if (attentionHeads <= 0 || attentionHeadDim <= 0 || contextDim <= 0 || transformerDepth <= 0) {
            throw new IllegalArgumentException("attention heads, head dimension, context dimension and depth must be positive");
        }
        Math.multiplyExact(attentionHeads, attentionHeadDim);
    }

    /** Combined attention width used by query, key, value and output projections. */
    public int innerDim() {
        return Math.multiplyExact(attentionHeads, attentionHeadDim);
    }

    /** Creates the common single-block configuration. */
    public static StableDiffusionTransformerConfig singleBlock(
            int attentionHeads, int attentionHeadDim, int contextDim) {
        return new StableDiffusionTransformerConfig(attentionHeads, attentionHeadDim, contextDim, 1);
    }
}
