package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

class StableDiffusionTransformerCheckpointMapperTest {

    private static final String PREFIX = "down_blocks.1.attentions.0.transformer_blocks.0.";

    private final StableDiffusionTransformerCheckpointMapper mapper =
            new StableDiffusionTransformerCheckpointMapper();

    private static StableDiffusionTransformerConfig config() {
        return new StableDiffusionTransformerConfig(2, 8, 12, 2);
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
    void mapsDiffusersBlockNamesToAljabrModuleStateNames() {
        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> source = checkpoint();
        source.put("unet.conv_in.weight",
                new StableDiffusionTransformerCheckpointMapper.CheckpointTensor(
                        new int[] {32, 4, 3, 3}, new float[32 * 4 * 3 * 3]));

        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> mapped =
                mapper.map(config(), PREFIX, source);

        assertThat(mapped).containsKeys(
                "norm1.weight",
                "attn1.query.weight",
                "attn1.key.weight",
                "attn1.value.weight",
                "attn1.output.weight",
                "norm2.weight",
                "attn2.query.weight",
                "attn2.key.weight",
                "attn2.value.weight",
                "attn2.output.weight",
                "norm3.weight",
                "ff_net_primary.projection.weight",
                "ff_net_secondary.weight");
        assertThat(mapped.size()).isEqualTo(mapper.parameterBindings().size());
    }

    @Test
    void validatesRequiredNamesWithoutRejectingOtherUnetWeights() {
        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> source = checkpoint();
        source.put("unet.conv_in.weight",
                new StableDiffusionTransformerCheckpointMapper.CheckpointTensor(
                        new int[] {32, 4, 3, 3}, new float[32 * 4 * 3 * 3]));

        mapper.validateTensorNames(PREFIX, source.keySet());
        source.remove(PREFIX + "attn2.to_k.weight");
        assertThatThrownBy(() -> mapper.validateTensorNames(PREFIX, source.keySet()))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("attn2.to_k.weight");
    }

    @Test
    void rejectsMismatchedProjectionShapes() {
        Map<String, StableDiffusionTransformerCheckpointMapper.CheckpointTensor> source = checkpoint();
        source.put(PREFIX + "attn2.to_k.weight",
                new StableDiffusionTransformerCheckpointMapper.CheckpointTensor(
                        new int[] {16, 16}, new float[16 * 16]));

        assertThatThrownBy(() -> mapper.map(config(), PREFIX, source))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("attn2.to_k.weight");
    }

    @Test
    void rejectsInvalidTransformerDimensions() {
        assertThatThrownBy(() -> new StableDiffusionTransformerConfig(0, 8, 12, 1))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> new StableDiffusionTransformerConfig(2, 8, 12, 0))
                .isInstanceOf(IllegalArgumentException.class);
    }
}
