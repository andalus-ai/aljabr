package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;

class StableDiffusionUNetSkipPlanTest {

    @Test
    void standardV1ProducesAndConsumesTwelveSkipsInLifoOrder() {
        StableDiffusionUNetSkipPlan plan =
                StableDiffusionUNetSkipPlan.from(StableDiffusionUNetConfig.stableDiffusionV1());

        assertThat(plan.skipTensorCount()).isEqualTo(12);
        assertThat(plan.produced()).hasSize(12);
        assertThat(plan.consumed()).hasSize(12);
        assertThat(plan.consumed().getFirst().consumerPath())
                .isEqualTo("up_blocks.0.resnets.0");
        assertThat(plan.consumed().getFirst().sourcePath())
                .isEqualTo("down_blocks.3.resnets.1");
        assertThat(plan.consumed().getLast().sourcePath()).isEqualTo("conv_in");
    }

    @Test
    void downsamplersPreserveTheirStageChannelsAndDecoderUsesThoseWidths() {
        StableDiffusionUNetSkipPlan plan =
                StableDiffusionUNetSkipPlan.from(StableDiffusionUNetConfig.stableDiffusionV1());

        assertThat(plan.produced())
                .anySatisfy(skip -> {
                    assertThat(skip.sourcePath()).isEqualTo("down_blocks.0.downsamplers.0.conv");
                    assertThat(skip.channels()).isEqualTo(320);
                    assertThat(skip.kind()).isEqualTo(StableDiffusionUNetSkipPlan.SkipKind.DOWNSAMPLE);
                });
        assertThat(plan.consumed().getFirst().skipChannels()).isEqualTo(1280);
        assertThat(plan.consumed().getFirst().concatenatedInputChannels()).isEqualTo(2560);
        assertThat(plan.consumed().get(6).consumerPath()).isEqualTo("up_blocks.2.resnets.0");
        assertThat(plan.consumed().get(6).skipChannels()).isEqualTo(640);
        assertThat(plan.consumed().get(6).concatenatedInputChannels()).isEqualTo(1920);
    }

    @Test
    void rejectsNullConfiguration() {
        assertThatThrownBy(() -> StableDiffusionUNetSkipPlan.from(null))
                .isInstanceOf(NullPointerException.class);
    }
}
