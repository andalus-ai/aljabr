package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;

import tech.kayys.aljabr.backend.cpu.CpuBackend;

import tech.kayys.aljabr.backend.cpu.CpuBackend;

class StableDiffusionMidBlock2DTest {

    private static final CpuBackend BACKEND = new CpuBackend();

    @Test
    void registersDiffusersCompatibleResnetAttentionHierarchy() {
        var backend = new CpuBackend();
        var block = new StableDiffusionMidBlock2D(
                new CpuBackend(), 64, 128, 4, 64, 1, 2,
                tech.kayys.aljabr.models.UNetAttentionFactory.spatialTransformer());

        assertThat(block.stateDict().keySet()).contains(
                "resnets.0.norm1.weight",
                "attentions.0.proj_in.weight",
                "resnets.1.norm1.weight",
                "attentions.1.proj_in.weight",
                "resnets.2.conv2.weight");
        assertThat(block.resnetCount()).isEqualTo(3);
        assertThat(block.attentionResnetPairCount()).isEqualTo(2);
    }

    @Test
    void rejectsUnsupportedDepthAndInvalidChannelHeadLayout() {
        var backend = new CpuBackend();
        assertThatThrownBy(() -> new StableDiffusionMidBlock2D(
                new CpuBackend(), 64, 128, 4, 64, 2, 1,
                tech.kayys.aljabr.models.UNetAttentionFactory.spatialTransformer()))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("transformerDepth=1");

        assertThatThrownBy(() -> new StableDiffusionMidBlock2D(
                new CpuBackend(), 64, 128, 3, 64, 1, 1,
                tech.kayys.aljabr.models.UNetAttentionFactory.spatialTransformer()))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("attention heads must divide channels");
    }
}
