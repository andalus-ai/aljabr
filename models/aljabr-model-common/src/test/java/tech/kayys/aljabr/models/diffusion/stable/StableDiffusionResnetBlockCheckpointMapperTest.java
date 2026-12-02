package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

class StableDiffusionResnetBlockCheckpointMapperTest {

    private static final String PREFIX = "down_blocks.1.resnets.0.";
    private final StableDiffusionResnetBlockCheckpointMapper mapper =
            new StableDiffusionResnetBlockCheckpointMapper();

    private static StableDiffusionResnetBlockCheckpointMapper.Config config() {
        return StableDiffusionResnetBlockCheckpointMapper.Config.standard(32, 64, 128);
    }

    private Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> checkpoint() {
        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> tensors =
                new LinkedHashMap<>();
        mapper.expectedTensorShapes(config()).forEach((suffix, shape) -> {
            int elements = 1;
            for (int dimension : shape) {
                elements = Math.multiplyExact(elements, dimension);
            }
            tensors.put(PREFIX + suffix,
                    new StableDiffusionTransformerCheckpointMapper.CheckpointTensor(
                            shape, new float[elements]));
        });
        return tensors;
    }

    @Test
    void mapsDiffusersResnetParametersAndAllowsUnrelatedWeights() {
        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> source = checkpoint();
        source.put("conv_in.weight",
                new StableDiffusionTransformerCheckpointMapper.CheckpointTensor(
                        new int[] {32, 4, 3, 3}, new float[32 * 4 * 3 * 3]));

        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> mapped =
                mapper.map(config(), PREFIX, source);

        assertThat(mapped).containsKeys(
                "norm1.weight", "norm1.bias",
                "conv1.weight", "conv1.bias",
                "time_emb_proj.weight", "time_emb_proj.bias",
                "norm2.weight", "norm2.bias",
                "conv2.weight", "conv2.bias",
                "conv_shortcut.weight", "conv_shortcut.bias");
        assertThat(mapped).hasSize(mapper.parameterBindings(config()).size());
    }

    @Test
    void omitsShortcutWhenWidthsMatch() {
        var sameWidth = StableDiffusionResnetBlockCheckpointMapper.Config.standard(32, 32, 128);
        assertThat(mapper.parameterBindings(sameWidth)).doesNotContainKeys(
                "conv_shortcut.weight", "conv_shortcut.bias");
        assertThat(mapper.expectedTensorShapes(sameWidth)).doesNotContainKeys(
                "conv_shortcut.weight", "conv_shortcut.bias");
    }

    @Test
    void rejectsMissingRequiredTensor() {
        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> source = checkpoint();
        source.remove(PREFIX + "time_emb_proj.weight");

        assertThatThrownBy(() -> mapper.map(config(), PREFIX, source))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("time_emb_proj.weight");
    }

    @Test
    void rejectsIncorrectConvolutionShape() {
        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> source = checkpoint();
        source.put(PREFIX + "conv2.weight",
                new StableDiffusionTransformerCheckpointMapper.CheckpointTensor(
                        new int[] {64, 64, 1, 1}, new float[64 * 64]));

        assertThatThrownBy(() -> mapper.map(config(), PREFIX, source))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("conv2.weight");
    }

    @Test
    void validatesPositiveDimensions() {
        assertThatThrownBy(() -> new StableDiffusionResnetBlockCheckpointMapper.Config(0, 32, 128, false))
                .isInstanceOf(IllegalArgumentException.class);
    }
}
