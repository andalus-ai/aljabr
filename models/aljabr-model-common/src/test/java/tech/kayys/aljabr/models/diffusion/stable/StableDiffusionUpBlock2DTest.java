package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;

import tech.kayys.aljabr.backend.cpu.CpuBackend;

import tech.kayys.aljabr.backend.cpu.CpuBackend;

class StableDiffusionUpBlock2DTest {

    private static final CpuBackend BACKEND = new CpuBackend();

    @Test
    void registersDiffusersCompatibleResnetAndUpsamplerPaths() {
        var backend = new CpuBackend();
        var block = new StableDiffusionUpBlock2D(
                new CpuBackend(), 0, 64, 64, List.of(32, 32, 32),
                64, 0, 0, 1, false, true, null);

        assertThat(block.stateDict().keySet()).contains(
                "resnets.0.norm1.weight",
                "resnets.2.conv2.weight",
                "upsamplers.0.conv.weight");
        assertThat(block.residualSampleCount()).isEqualTo(3);
        assertThat(block.hasCrossAttention()).isFalse();
        assertThat(block.hasUpsampler()).isTrue();
    }

    @Test
    void registersAttentionForEachSkipFusionResnet() {
        var backend = new CpuBackend();
        var block = new StableDiffusionUpBlock2D(
                new CpuBackend(), 0, 64, 64, List.of(32, 32, 32),
                64, 4, 64, 1, true, false,
                tech.kayys.aljabr.models.UNetAttentionFactory.spatialTransformer());

        assertThat(block.stateDict().keySet()).anyMatch(name -> name.startsWith("attentions.0."));
        assertThat(block.stateDict().keySet()).anyMatch(name -> name.startsWith("attentions.2."));
        assertThat(block.hasUpsampler()).isFalse();
    }

    @Test
    void rejectsIncorrectSkipCountAndUnsupportedAttentionDepth() {
        var backend = new CpuBackend();
        assertThatThrownBy(() -> new StableDiffusionUpBlock2D(
                new CpuBackend(), 0, 64, 64, List.of(32, 32, 32),
                64, 0, 0, 1, false, false, null)
                .forward(null, List.of(), null, null))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("expected 3 residual samples");

        assertThatThrownBy(() -> new StableDiffusionUpBlock2D(
                new CpuBackend(), 0, 64, 64, List.of(32, 32, 32),
                64, 4, 64, 2, true, false,
                tech.kayys.aljabr.models.UNetAttentionFactory.spatialTransformer()))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("transformerDepth=1");
    }
}
