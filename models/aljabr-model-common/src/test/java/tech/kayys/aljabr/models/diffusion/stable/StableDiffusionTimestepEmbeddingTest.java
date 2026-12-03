package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class StableDiffusionTimestepEmbeddingTest {

    @Test
    void registersDiffusersCompatibleLinearParameterNamesAndDimensions() {
        StableDiffusionTimestepEmbedding embedding =
                new StableDiffusionTimestepEmbedding(new CpuBackend(), 32, 128);

        Map<String, Tensor> parameters = embedding.namedParameters();

        assertThat(parameters.keySet()).containsExactlyInAnyOrder(
                "linear_1.weight", "linear_1.bias",
                "linear_2.weight", "linear_2.bias");
        assertThat(parameters.get("linear_1.weight").shape().dim(0)).isEqualTo(128);
        assertThat(parameters.get("linear_1.weight").shape().dim(1)).isEqualTo(32);
        assertThat(parameters.get("linear_2.weight").shape().dim(0)).isEqualTo(128);
        assertThat(parameters.get("linear_2.weight").shape().dim(1)).isEqualTo(128);
    }

    @Test
    void projectsSinusoidalFeaturesThroughSiluMlp() {
        var backend = new CpuBackend();
        StableDiffusionTimestepEmbedding embedding =
                new StableDiffusionTimestepEmbedding(backend, 4, 8);
        Tensor input = TensorFactory.of(new float[] {
                0.1f, 0.2f, 0.3f, 0.4f,
                0.5f, 0.6f, 0.7f, 0.8f
        }, backend, 2, 4);
        Tensor output = null;
        try {
            output = embedding.forward(input);
            assertThat(output.shape().dim(0)).isEqualTo(2);
            assertThat(output.shape().dim(1)).isEqualTo(8);
        } finally {
            if (output != null) {
                output.release();
            }
            input.release();
            embedding.close();
        }
    }

    @Test
    void rejectsNonPositiveDimensions() {
        assertThatThrownBy(() -> new StableDiffusionTimestepEmbedding(new CpuBackend(), 0, 128))
                .isInstanceOf(IllegalArgumentException.class);
    }
}
