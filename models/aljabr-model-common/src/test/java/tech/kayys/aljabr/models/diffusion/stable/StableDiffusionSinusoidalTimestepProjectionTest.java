package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class StableDiffusionSinusoidalTimestepProjectionTest {

    @Test
    void emitsCosineThenSineFeaturesAndPadsOddDimensions() {
        var backend = new CpuBackend();
        var projection = new StableDiffusionSinusoidalTimestepProjection(
                backend, 5, true, 0.0f, 10_000.0f);
        Tensor timesteps = TensorFactory.of(new float[] {0.0f}, backend, 1);
        Tensor result = null;
        try {
            result = projection.forward(timesteps);
            assertThat(result.shape().rank()).isEqualTo(2);
            assertThat(result.shape().dim(0)).isEqualTo(1);
            assertThat(result.shape().dim(1)).isEqualTo(5);
            assertThat(result.toFloatArray()).containsExactly(1.0f, 1.0f, 0.0f, 0.0f, 0.0f);
        } finally {
            if (result != null) {
                result.release();
            }
            timesteps.release();
            projection.close();
            backend.close();
        }
    }

    @Test
    void supportsSinThenCosOrderingAndFrequencyShift() {
        var backend = new CpuBackend();
        var projection = new StableDiffusionSinusoidalTimestepProjection(
                backend, 4, false, 1.0f, 10_000.0f);
        Tensor timesteps = TensorFactory.of(new float[] {1.0f}, backend, 1);
        Tensor result = null;
        try {
            result = projection.forward(timesteps);
            float[] values = result.toFloatArray();
            assertThat(values[0]).isCloseTo((float) Math.sin(1.0), org.assertj.core.data.Offset.offset(1.0e-6f));
            assertThat(values[1]).isCloseTo((float) Math.sin(0.0001), org.assertj.core.data.Offset.offset(1.0e-6f));
            assertThat(values[2]).isCloseTo((float) Math.cos(1.0), org.assertj.core.data.Offset.offset(1.0e-6f));
            assertThat(values[3]).isCloseTo((float) Math.cos(0.0001), org.assertj.core.data.Offset.offset(1.0e-6f));
        } finally {
            if (result != null) {
                result.release();
            }
            timesteps.release();
            projection.close();
            backend.close();
        }
    }

    @Test
    void rejectsInvalidFrequencyConfiguration() {
        assertThatThrownBy(() -> new StableDiffusionSinusoidalTimestepProjection(
                new CpuBackend(), 4, true, 2.0f, 10_000.0f))
                .isInstanceOf(IllegalArgumentException.class);
    }
}
