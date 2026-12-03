package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;

import tech.kayys.aljabr.backend.cpu.CpuBackend;

import tech.kayys.aljabr.backend.cpu.CpuBackend;

class StableDiffusionDownBlock2DTest {

    private static final CpuBackend BACKEND = new CpuBackend();

    @Test
    void registersDiffusersCompatibleResnetAndDownsamplerPaths() {
        var backend = new CpuBackend();
        var block = new StableDiffusionDownBlock2D(
                new CpuBackend(), 0, 320, 320, 2, 1280,
                0, 0, 1, false, true, null);

        assertThat(block.stateDict().keySet()).contains(
                "resnets.0.norm1.weight",
                "resnets.1.conv2.weight",
                "downsamplers.0.conv.weight");
        assertThat(block.residualSampleCount()).isEqualTo(3);
        assertThat(block.hasCrossAttention()).isFalse();
        assertThat(block.hasDownsampler()).isTrue();
    }

    @Test
    void registersAttentionAlongsideEachResidualBlock() {
        var backend = new CpuBackend();
        var block = new StableDiffusionDownBlock2D(
                new CpuBackend(), 0, 320, 320, 2, 1280,
                8, 768, 1, true, false,
                tech.kayys.aljabr.models.UNetAttentionFactory.spatialTransformer());

        assertThat(block.stateDict().keySet()).anyMatch(name -> name.startsWith("attentions.0."));
        assertThat(block.stateDict().keySet()).anyMatch(name -> name.startsWith("attentions.1."));
        assertThat(block.residualSampleCount()).isEqualTo(2);
    }

    @Test
    void rejectsUnsupportedTransformerDepthAndInvalidAttentionPolicy() {
        var backend = new CpuBackend();
        assertThatThrownBy(() -> new StableDiffusionDownBlock2D(
                new CpuBackend(), 0, 320, 320, 2, 1280, 8, 768, 2,
                true, false, tech.kayys.aljabr.models.UNetAttentionFactory.spatialTransformer()))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("transformerDepth=1");

        assertThatThrownBy(() -> new StableDiffusionDownBlock2D(
                new CpuBackend(), 0, 320, 320, 2, 1280, 8, 768, 1,
                false, false, null))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("ResNet-only");
    }
}
