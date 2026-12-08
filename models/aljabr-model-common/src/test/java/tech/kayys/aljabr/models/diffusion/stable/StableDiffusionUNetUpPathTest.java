package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.models.UNetAttentionFactory;

class StableDiffusionUNetUpPathTest {

    @Test
    void composesDecoderStagesFromExecutionPlanAndSkipLedger() {
        try (var path = new StableDiffusionUNetUpPath(
                new CpuBackend(), twoStageConfig(), UNetAttentionFactory.spatialTransformer())) {

            assertThat(path.residualSampleCount()).isEqualTo(4);
            assertThat(path.stages()).hasSize(2);

            var first = path.stages().get(0);
            assertThat(first.hiddenChannels()).isEqualTo(64);
            assertThat(first.outChannels()).isEqualTo(64);
            assertThat(first.skipChannels()).containsExactly(64, 32);
            assertThat(first.hasCrossAttention()).isFalse();
            assertThat(first.hasUpsampler()).isTrue();

            var second = path.stages().get(1);
            assertThat(second.hiddenChannels()).isEqualTo(64);
            assertThat(second.outChannels()).isEqualTo(32);
            assertThat(second.skipChannels()).containsExactly(32, 32);
            assertThat(second.hasCrossAttention()).isTrue();
            assertThat(second.hasUpsampler()).isFalse();

            assertThat(path.stateDict().keySet()).contains(
                    "up_blocks.0.resnets.0.norm1.weight",
                    "up_blocks.1.attentions.0.proj_in.weight",
                    "up_blocks.1.resnets.1.conv2.weight");
        }
    }

    @Test
    void requiresAttentionFactoryOnlyWhenAnUpStageUsesCrossAttention() {
        assertThatThrownBy(() -> new StableDiffusionUNetUpPath(
                new CpuBackend(), twoStageConfig(), null))
                .isInstanceOf(NullPointerException.class)
                .hasMessageContaining("attentionFactory");
    }

    @Test
    void rejectsUnaryForwardBecauseResidualsAndConditioningAreRequired() {
        try (var path = new StableDiffusionUNetUpPath(new CpuBackend(), twoStageConfig(), UNetAttentionFactory.spatialTransformer())) {
            assertThatThrownBy(() -> path.forward(null))
                    .isInstanceOf(UnsupportedOperationException.class)
                    .hasMessageContaining("hidden state, residual samples, and time embedding");
        }
    }

    private static StableDiffusionUNetConfig twoStageConfig() {
        return new StableDiffusionUNetConfig(
                4,
                4,
                List.of(32, 64),
                List.of(
                        StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION,
                        StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY),
                List.of(1, 1),
                List.of(1, 1),
                List.of(4, 4),
                16,
                32,
                128,
                1,
                StableDiffusionUNetConfig.ResnetTimeScaleShift.ADDITIVE);
    }
}
