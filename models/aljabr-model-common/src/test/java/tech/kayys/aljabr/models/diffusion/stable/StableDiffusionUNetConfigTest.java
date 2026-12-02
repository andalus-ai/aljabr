package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.Test;

class StableDiffusionUNetConfigTest {

    @Test
    void describesStableDiffusionV1DownMidAndUpTopology() {
        StableDiffusionUNetConfig config = StableDiffusionUNetConfig.stableDiffusionV1();

        assertThat(config.inChannels()).isEqualTo(4);
        assertThat(config.outChannels()).isEqualTo(4);
        assertThat(config.crossAttentionDim()).isEqualTo(768);
        assertThat(config.timeEmbeddingDim()).isEqualTo(1280);
        assertThat(config.downStages()).containsExactly(
                new StableDiffusionUNetConfig.DownStage(0, 320,
                        StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION, 2, 1, 8, true),
                new StableDiffusionUNetConfig.DownStage(1, 640,
                        StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION, 2, 1, 8, true),
                new StableDiffusionUNetConfig.DownStage(2, 1280,
                        StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION, 2, 1, 8, true),
                new StableDiffusionUNetConfig.DownStage(3, 1280,
                        StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY, 2, 1, 8, false));
        assertThat(config.upStages()).containsExactly(
                new StableDiffusionUNetConfig.UpStage(0, 3, 1280,
                        StableDiffusionUNetConfig.UpBlockType.RESNET_ONLY, 3, 1, 8, true),
                new StableDiffusionUNetConfig.UpStage(1, 2, 1280,
                        StableDiffusionUNetConfig.UpBlockType.CROSS_ATTENTION, 3, 1, 8, true),
                new StableDiffusionUNetConfig.UpStage(2, 1, 640,
                        StableDiffusionUNetConfig.UpBlockType.CROSS_ATTENTION, 3, 1, 8, true),
                new StableDiffusionUNetConfig.UpStage(3, 0, 320,
                        StableDiffusionUNetConfig.UpBlockType.CROSS_ATTENTION, 3, 1, 8, false));
        assertThat(config.midBlock()).isEqualTo(
                new StableDiffusionUNetConfig.MidBlock(1280, 2, true, 1, 8));
    }

    @Test
    void stableDiffusionV2Uses1024DimensionalCrossAttention() {
        assertThat(StableDiffusionUNetConfig.stableDiffusionV2().crossAttentionDim())
                .isEqualTo(1024);
    }

    @Test
    void rejectsInconsistentStageArrays() {
        assertThatThrownBy(() -> new StableDiffusionUNetConfig(
                4, 4, List.of(320, 640),
                List.of(StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION),
                List.of(2, 2), List.of(1, 1), List.of(8, 8),
                768, 32, 1280, 1, StableDiffusionUNetConfig.ResnetTimeScaleShift.ADDITIVE))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("downBlockTypes");
    }

    @Test
    void rejectsChannelsThatCannotUseConfiguredGroupNorm() {
        assertThatThrownBy(() -> new StableDiffusionUNetConfig(
                4, 4, List.of(320, 642),
                List.of(StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION,
                        StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY),
                List.of(2, 2), List.of(1, 1), List.of(8, 8),
                768, 32, 1280, 1, StableDiffusionUNetConfig.ResnetTimeScaleShift.ADDITIVE))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("normNumGroups");
    }

    @Test
    void rejectsStageWithoutCrossAttentionForConditionalFamily() {
        assertThatThrownBy(() -> new StableDiffusionUNetConfig(
                4, 4, List.of(320, 640),
                List.of(StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY,
                        StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY),
                List.of(2, 2), List.of(1, 1), List.of(8, 8),
                768, 32, 1280, 1, StableDiffusionUNetConfig.ResnetTimeScaleShift.ADDITIVE))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("cross-attention");
    }
}
