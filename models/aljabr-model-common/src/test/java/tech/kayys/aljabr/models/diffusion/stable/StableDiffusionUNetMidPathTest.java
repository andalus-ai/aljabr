package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.models.UNetAttentionFactory;

class StableDiffusionUNetMidPathTest {

    @Test
    void composesMidBlockFromFamilyExecutionPlan() {
        var config = twoStageConfig();
        try (var path = new StableDiffusionUNetMidPath(
                new CpuBackend(), config, UNetAttentionFactory.spatialTransformer())) {

            assertThat(path.executionPlan().midStage().channels()).isEqualTo(64);
            assertThat(path.executionPlan().midStage().residualBlocks()).isEqualTo(2);
            assertThat(path.executionPlan().midStage().attentionHeads()).isEqualTo(4);
            assertThat(path.executionPlan().midStage().contextDimension()).isEqualTo(16);

            assertThat(path.block().channels()).isEqualTo(64);
            assertThat(path.block().resnetCount()).isEqualTo(2);
            assertThat(path.block().attentionResnetPairCount()).isEqualTo(1);
            assertThat(path.stateDict().keySet()).contains(
                    "mid_block.resnets.0.norm1.weight",
                    "mid_block.attentions.0.proj_in.weight",
                    "mid_block.resnets.1.conv2.weight");
        }
    }

    @Test
    void requiresAnAttentionFactoryForTheCurrentCrossAttentionMidBlock() {
        assertThatThrownBy(() -> new StableDiffusionUNetMidPath(
                new CpuBackend(), twoStageConfig(), null))
                .isInstanceOf(NullPointerException.class)
                .hasMessageContaining("attentionFactory");
    }

    @Test
    void rejectsUnaryForwardBecauseConditioningIsRequired() {
        try (var path = new StableDiffusionUNetMidPath(new CpuBackend(), twoStageConfig(), UNetAttentionFactory.spatialTransformer())) {
            assertThatThrownBy(() -> path.forward(null))
                    .isInstanceOf(UnsupportedOperationException.class)
                    .hasMessageContaining("hidden state, timestep conditioning, and encoder context");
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
