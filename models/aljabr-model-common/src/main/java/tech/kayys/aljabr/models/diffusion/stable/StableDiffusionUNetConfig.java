package tech.kayys.aljabr.models.diffusion.stable;

import java.util.List;
import java.util.Objects;

/**
 * Immutable, execution-independent description of a Diffusers-style
 * Stable Diffusion conditional UNet family.
 *
 * <p>This describes checkpoint topology, not an executable Aljabr module
 * graph. It is deliberately separate from tensor storage and backend APIs.</p>
 */
public record StableDiffusionUNetConfig(
        int inChannels,
        int outChannels,
        int contextDim,
        int normGroups,
        int layersPerBlock,
        int transformerDepth,
        List<Integer> blockOutChannels,
        List<Integer> attentionHeads,
        List<BlockKind> downBlockKinds,
        List<BlockKind> upBlockKinds,
        boolean midBlockHasAttention) {

    public StableDiffusionUNetConfig {
        if (inChannels <= 0 || outChannels <= 0 || contextDim <= 0
                || normGroups <= 0 || layersPerBlock <= 0 || transformerDepth <= 0) {
            throw new IllegalArgumentException("UNet dimensions and block counts must be positive");
        }
        blockOutChannels = List.copyOf(Objects.requireNonNull(blockOutChannels, "blockOutChannels"));
        attentionHeads = List.copyOf(Objects.requireNonNull(attentionHeads, "attentionHeads"));
        downBlockKinds = List.copyOf(Objects.requireNonNull(downBlockKinds, "downBlockKinds"));
        upBlockKinds = List.copyOf(Objects.requireNonNull(upBlockKinds, "upBlockKinds"));
        int stages = blockOutChannels.size();
        if (stages < 2 || attentionHeads.size() != stages
                || downBlockKinds.size() != stages || upBlockKinds.size() != stages) {
            throw new IllegalArgumentException(
                    "blockOutChannels, attentionHeads, downBlockKinds and upBlockKinds "
                            + "must have the same length (at least two)");
        }
        for (int i = 0; i < stages; i++) {
            int channels = blockOutChannels.get(i);
            int heads = attentionHeads.get(i);
            if (channels <= 0 || channels % normGroups != 0) {
                throw new IllegalArgumentException(
                        "blockOutChannels[" + i + "] must be positive and divisible by normGroups");
            }
            if (heads <= 0 || channels % heads != 0) {
                throw new IllegalArgumentException(
                        "attentionHeads[" + i + "] must be positive and divide blockOutChannels[" + i + "]");
            }
            Objects.requireNonNull(downBlockKinds.get(i), "downBlockKinds contains null");
            Objects.requireNonNull(upBlockKinds.get(i), "upBlockKinds contains null");
        }
        if (downBlockKinds.get(0) != BlockKind.CROSS_ATTENTION_DOWN
                && downBlockKinds.stream().noneMatch(BlockKind::isCrossAttention)) {
            throw new IllegalArgumentException("Stable Diffusion conditional UNet requires cross-attention");
        }
        if (upBlockKinds.stream().noneMatch(BlockKind::isCrossAttention)) {
            throw new IllegalArgumentException("Stable Diffusion conditional UNet requires cross-attention up block");
        }
        if (downBlockKinds.stream().anyMatch(kind -> !kind.isDown())
                || upBlockKinds.stream().anyMatch(kind -> !kind.isUp())) {
            throw new IllegalArgumentException("downBlockKinds and upBlockKinds contain incompatible block kinds");
        }
    }

    /** Canonical Stable Diffusion 1.x UNet topology (four resolution levels). */
    public static StableDiffusionUNetConfig stableDiffusionV1() {
        return new StableDiffusionUNetConfig(
                4, 4, 768, 32, 2, 1,
                List.of(320, 640, 1280, 1280),
                List.of(8, 8, 8, 8),
                List.of(
                        BlockKind.CROSS_ATTENTION_DOWN,
                        BlockKind.CROSS_ATTENTION_DOWN,
                        BlockKind.CROSS_ATTENTION_DOWN,
                        BlockKind.DOWN),
                List.of(
                        BlockKind.UP,
                        BlockKind.CROSS_ATTENTION_UP,
                        BlockKind.CROSS_ATTENTION_UP,
                        BlockKind.CROSS_ATTENTION_UP),
                true);
    }

    public int stageCount() {
        return blockOutChannels.size();
    }

    public int timeEmbeddingDim() {
        return Math.multiplyExact(blockOutChannels.getFirst(), 4);
    }

    public enum BlockKind {
        DOWN,
        CROSS_ATTENTION_DOWN,
        UP,
        CROSS_ATTENTION_UP;

        public boolean isDown() {
            return this == DOWN || this == CROSS_ATTENTION_DOWN;
        }

        public boolean isUp() {
            return this == UP || this == CROSS_ATTENTION_UP;
        }

        public boolean isCrossAttention() {
            return this == CROSS_ATTENTION_DOWN || this == CROSS_ATTENTION_UP;
        }
    }
}
