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
    }

    @Test
    void producesDeterministicPathsAndCorrectAttentionDepth() {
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
                4, 4, 768, 32, 2, 1,
                List.of(320, 640), List.of(8),
                List.of(StableDiffusionUNetConfig.BlockKind.CROSS_ATTENTION_DOWN,
                        StableDiffusionUNetConfig.BlockKind.DOWN),
                List.of(StableDiffusionUNetConfig.BlockKind.UP,
                        StableDiffusionUNetConfig.BlockKind.CROSS_ATTENTION_UP),
                true)).isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void rejectsNonConditionalDownOrUpTopology() {
        assertThatThrownBy(() -> new StableDiffusionUNetConfig(
                4, 4, 768, 32, 2, 1,
                List.of(320, 640), List.of(8, 8),
                List.of(StableDiffusionUNetConfig.BlockKind.DOWN,
                        StableDiffusionUNetConfig.BlockKind.DOWN),
                List.of(StableDiffusionUNetConfig.BlockKind.UP,
                        StableDiffusionUNetConfig.BlockKind.UP),
                false)).isInstanceOf(IllegalArgumentException.class);
    }
}
