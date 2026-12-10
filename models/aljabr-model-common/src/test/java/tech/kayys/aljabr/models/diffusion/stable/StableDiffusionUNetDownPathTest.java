package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.models.UNetAttentionFactory;

class StableDiffusionUNetDownPathTest {

    @Test
    void composesInputProjectionAndStagesFromExecutionPlan() {
        var config = twoStageConfig();
        try (var path = new StableDiffusionUNetDownPath(
                new CpuBackend(), config, UNetAttentionFactory.spatialTransformer())) {

            assertThat(path.stages()).hasSize(2);
            assertThat(path.stages().get(0).inChannels()).isEqualTo(32);
            assertThat(path.stages().get(0).outChannels()).isEqualTo(32);
            assertThat(path.stages().get(0).hasCrossAttention()).isTrue();
            assertThat(path.stages().get(0).hasDownsampler()).isTrue();

            assertThat(path.stages().get(1).inChannels()).isEqualTo(32);
            assertThat(path.stages().get(1).outChannels()).isEqualTo(64);
            assertThat(path.stages().get(1).hasCrossAttention()).isFalse();
            assertThat(path.stages().get(1).hasDownsampler()).isFalse();

            assertThat(path.residualSampleCount()).isEqualTo(4);
            assertThat(path.executionPlan().skipPlan().produced())
                    .extracting(StableDiffusionUNetSkipPlan.SkipTensor::sourcePath)
                    .containsExactly(
                            "conv_in",
                            "down_blocks.0.resnets.0",
                            "down_blocks.0.downsamplers.0.conv",
                            "down_blocks.1.resnets.0");

            assertThat(path.stateDict().keySet()).contains(
                    "conv_in.weight",
                    "down_blocks.0.resnets.0.norm1.weight",
                    "down_blocks.0.downsamplers.0.conv.weight",
                    "down_blocks.1.resnets.0.norm1.weight");
            assertThat(path.stateDict().keySet())
                    .anyMatch(name -> name.startsWith("down_blocks.0.attentions.0."));
            assertThat(path.stateDict().keySet())
                    .noneMatch(name -> name.startsWith("down_blocks.1.attentions."));
        }
    }

    @Test
    void requiresAnAttentionFactoryWhenTheConfigurationUsesCrossAttention() {
        assertThatThrownBy(() -> new StableDiffusionUNetDownPath(
                new CpuBackend(), twoStageConfig(), null))
                .isInstanceOf(NullPointerException.class)
                .hasMessageContaining("attentionFactory");
    }

    @Test
    void rejectsUnaryForwardBecauseConditioningIsRequired() {
        try (var path = new StableDiffusionUNetDownPath(new CpuBackend(), twoStageConfig(), UNetAttentionFactory.spatialTransformer())) {
            assertThatThrownBy(() -> path.forward(null))
                    .isInstanceOf(UnsupportedOperationException.class)
                    .hasMessageContaining("timestep conditioning; use forward(input, timeEmbedding, context)");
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
                64,
                1,
                StableDiffusionUNetConfig.ResnetTimeScaleShift.ADDITIVE);
    }
}
