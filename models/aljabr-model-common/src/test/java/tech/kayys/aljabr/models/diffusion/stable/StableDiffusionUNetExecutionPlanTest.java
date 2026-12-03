package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;

class StableDiffusionUNetExecutionPlanTest {

    @Test
    void describesCanonicalDownMidAndUpStageConstruction() {
        StableDiffusionUNetExecutionPlan plan = StableDiffusionUNetExecutionPlan.from(
                StableDiffusionUNetConfig.stableDiffusionV1());

        assertThat(plan.downStages()).hasSize(4);
        assertThat(plan.downStages().get(0).inputChannels()).isEqualTo(320);
        assertThat(plan.downStages().get(0).outputChannels()).isEqualTo(320);
        assertThat(plan.downStages().get(0).downsamplerInputChannels()).isEqualTo(320);
        assertThat(plan.downStages().get(0).downsamplerOutputChannels()).isEqualTo(320);
        assertThat(plan.downStages().get(1).inputChannels()).isEqualTo(320);
        assertThat(plan.downStages().get(1).resnets().getFirst().outputChannels()).isEqualTo(640);

        assertThat(plan.midStage().channels()).isEqualTo(1280);
        assertThat(plan.midStage().residualBlocks()).isEqualTo(2);
        assertThat(plan.midStage().hasCrossAttention()).isTrue();
        assertThat(plan.midStage().contextDimension()).isEqualTo(768);

        assertThat(plan.upStages()).hasSize(4);
        assertThat(plan.upStages().get(0).outputChannels()).isEqualTo(1280);
        assertThat(plan.upStages().get(0).upsamplerInputChannels()).isEqualTo(1280);
        assertThat(plan.upStages().get(0).upsamplerOutputChannels()).isEqualTo(1280);
        assertThat(plan.upStages().get(2).outputChannels()).isEqualTo(640);
        assertThat(plan.upStages().get(3).outputChannels()).isEqualTo(320);
    }

    @Test
    void decoderResnetsCarryExactSkipSourceAndConcatenatedInputWidth() {
        StableDiffusionUNetExecutionPlan plan = StableDiffusionUNetExecutionPlan.from(
                StableDiffusionUNetConfig.stableDiffusionV1());

        var first = plan.upStages().get(0).resnets().get(0);
        assertThat(first.skipSourcePath()).isEqualTo("down_blocks.3.resnets.1");
        assertThat(first.skipChannels()).isEqualTo(1280);
        assertThat(first.inputChannels()).isEqualTo(2560);

        var stageTwoFirst = plan.upStages().get(2).resnets().get(0);
        assertThat(stageTwoFirst.skipSourcePath())
                .isEqualTo("down_blocks.1.downsamplers.0.conv");
        assertThat(stageTwoFirst.skipChannels()).isEqualTo(640);
        assertThat(stageTwoFirst.inputChannels()).isEqualTo(1920);

        var finalResnet = plan.upStages().get(3).resnets().get(2);
        assertThat(finalResnet.skipSourcePath()).isEqualTo("conv_in");
        assertThat(finalResnet.inputChannels()).isEqualTo(640);
    }

    @Test
    void exposesImmutableStageAndResnetCollections() {
        StableDiffusionUNetExecutionPlan plan = StableDiffusionUNetExecutionPlan.from(
                StableDiffusionUNetConfig.stableDiffusionV1());

        assertThatThrownBy(() -> plan.downStages().clear())
                .isInstanceOf(UnsupportedOperationException.class);
        assertThatThrownBy(() -> plan.downStages().getFirst().resnets().clear())
                .isInstanceOf(UnsupportedOperationException.class);
        assertThatThrownBy(() -> plan.upStages().getFirst().resnets().clear())
                .isInstanceOf(UnsupportedOperationException.class);
    }

    @Test
    void rejectsNullConfiguration() {
        assertThatThrownBy(() -> StableDiffusionUNetExecutionPlan.from(null))
                .isInstanceOf(NullPointerException.class);
    }

    @Test
    void stableDiffusionV2RetainsItsContextDimension() {
        StableDiffusionUNetExecutionPlan plan = StableDiffusionUNetExecutionPlan.from(
                StableDiffusionUNetConfig.stableDiffusionV2());

        assertThat(plan.midStage().contextDimension()).isEqualTo(1024);
        assertThat(plan.downStages().getFirst().resnets().getFirst().contextDimension())
                .isEqualTo(1024);
    }
}
