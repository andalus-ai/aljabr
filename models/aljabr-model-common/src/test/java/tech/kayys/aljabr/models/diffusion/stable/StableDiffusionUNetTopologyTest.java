package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.Test;

class StableDiffusionUNetTopologyTest {

    private final StableDiffusionUNetTopology topology = new StableDiffusionUNetTopology();

    @Test
    void describesCanonicalStableDiffusionV1DiffusersHierarchy() {
        var config = StableDiffusionUNetConfig.stableDiffusionV1();
        var paths = topology.describe(config);

        assertThat(paths).extracting(StableDiffusionUNetTopology.ModulePath::path)
                .contains(
                        "conv_in",
                        "time_embedding.linear_1",
                        "time_embedding.linear_2",
                        "down_blocks.0.resnets.0",
                        "down_blocks.0.attentions.0",
                        "down_blocks.0.downsamplers.0.conv",
                        "down_blocks.3.resnets.1",
                        "mid_block.resnets.0",
                        "mid_block.attentions.0",
                        "mid_block.resnets.1",
                        "up_blocks.0.resnets.0",
                        "up_blocks.0.resnets.2",
                        "up_blocks.0.upsamplers.0",
                        "up_blocks.3.attentions.2",
                        "conv_norm_out",
                        "conv_out");
        assertThat(paths).extracting(StableDiffusionUNetTopology.ModulePath::path)
                .doesNotContain("up_blocks.0.attentions.0");
    }

    @Test
    void derivesResnetInputWidthsFromTheSkipLedger() {
        var paths = topology.describe(StableDiffusionUNetConfig.stableDiffusionV1());

        assertThat(find(paths, "up_blocks.0.resnets.0").inputChannels()).isEqualTo(2560);
        assertThat(find(paths, "up_blocks.0.resnets.1").inputChannels()).isEqualTo(2560);
        assertThat(find(paths, "up_blocks.0.resnets.2").inputChannels()).isEqualTo(2560);
        assertThat(find(paths, "up_blocks.2.resnets.0").inputChannels()).isEqualTo(1920);
        assertThat(find(paths, "up_blocks.3.resnets.2").inputChannels()).isEqualTo(640);
    }

    @Test
    void downAndUpSamplingPreserveTheChannelsOfTheirOwningStage() {
        var paths = topology.describe(StableDiffusionUNetConfig.stableDiffusionV1());

        var downsample = find(paths, "down_blocks.0.downsamplers.0.conv");
        assertThat(downsample.inputChannels()).isEqualTo(320);
        assertThat(downsample.outputChannels()).isEqualTo(320);

        var upsample = find(paths, "up_blocks.1.upsamplers.0");
        assertThat(upsample.inputChannels()).isEqualTo(1280);
        assertThat(upsample.outputChannels()).isEqualTo(1280);
    }

    @Test
    void producesDeterministicPathsAndPerStageAttentionDepth() {
        var config = StableDiffusionUNetConfig.stableDiffusionV1();
        var first = topology.describe(config);
        var second = topology.describe(config);

        assertThat(first).containsExactlyElementsOf(second);
        assertThat(first.stream()
                .filter(path -> path.kind() == StableDiffusionUNetTopology.ModuleKind.ATTENTION)
                .allMatch(path -> path.transformerDepth() == 1)).isTrue();
    }

    @Test
    void validatesParallelStageLists() {
        assertThatThrownBy(() -> new StableDiffusionUNetConfig(
                4, 4, List.of(320, 640),
                List.of(StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION,
                        StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY),
                List.of(2, 2), List.of(1), List.of(8, 8),
                768, 32, 1280, 1,
                StableDiffusionUNetConfig.ResnetTimeScaleShift.ADDITIVE))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void rejectsTopologyWithoutCrossAttentionDownBlock() {
        assertThatThrownBy(() -> new StableDiffusionUNetConfig(
                4, 4, List.of(320, 640),
                List.of(StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY,
                        StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY),
                List.of(2, 2), List.of(1, 1), List.of(8, 8),
                768, 32, 1280, 1,
                StableDiffusionUNetConfig.ResnetTimeScaleShift.ADDITIVE))
                .isInstanceOf(IllegalArgumentException.class);
    }

    private static StableDiffusionUNetTopology.ModulePath find(
            List<StableDiffusionUNetTopology.ModulePath> paths, String name) {
        return paths.stream().filter(path -> path.path().equals(name)).findFirst().orElseThrow();
    }
}
