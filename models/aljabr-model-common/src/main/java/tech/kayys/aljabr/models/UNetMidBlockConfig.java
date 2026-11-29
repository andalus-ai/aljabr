package tech.kayys.aljabr.models;

import java.util.List;
import java.util.Objects;

/** Immutable bottleneck policy for a conditional 2D UNet. */
public record UNetMidBlockConfig(int residualBlocks, Integer attentionHeads) {
    public UNetMidBlockConfig {
        if (residualBlocks <= 0) throw new IllegalArgumentException("mid-block residualBlocks must be positive");
        if (attentionHeads != null && attentionHeads <= 0) throw new IllegalArgumentException("mid-block attentionHeads must be positive when attention is enabled");
    }

    /** Retains the historical policy: one residual block and final-stage attention. */
    public static UNetMidBlockConfig fromBottleneckStage(UNetStageConfig stage) {
        Objects.requireNonNull(stage, "bottleneck stage must not be null");
        return new UNetMidBlockConfig(1, stage.attentionHeads());
    }

    public boolean hasAttention() { return attentionHeads != null; }

    public int attentionHeadDim(int channels) {
        if (attentionHeads == null) throw new IllegalStateException("attention is disabled for the mid block");
        if (channels <= 0 || channels % attentionHeads != 0) {
            throw new IllegalArgumentException("mid-block channels must be divisible by attentionHeads");
        }
        return channels / attentionHeads;
    }

    public void validateChannels(int channels) {
        if (attentionHeads != null && channels % attentionHeads != 0) {
            throw new IllegalArgumentException("bottleneck channels must be divisible by mid-block attentionHeads");
        }
    }
}
