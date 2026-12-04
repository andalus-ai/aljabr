package tech.kayys.aljabr.core.nn;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.*;

class SinusoidalPositionEncodingTest {
    @Test
    void addsPositionPrefixToRankTwoSequence() {
        CpuBackend backend = new CpuBackend();
        SinusoidalPositionEncoding encoding = new SinusoidalPositionEncoding(16, 4);
        try (Tensor input = TensorFactory.zeros(backend, 3, 4);
             Tensor output = encoding.addTo(input)) {
            assertArrayEquals(new long[]{3, 4}, output.shape().dims());
            assertArrayEquals(new float[]{0f, 0f, 1f, 1f},
                    java.util.Arrays.copyOf(output.toFloatArray(), 4), 1.0e-7f);
        } finally {
            backend.close();
        }
    }

    @Test
    void broadcastsSamePositionPrefixAcrossBatch() {
        CpuBackend backend = new CpuBackend();
        SinusoidalPositionEncoding encoding = new SinusoidalPositionEncoding(16, 4);
        try (Tensor input = TensorFactory.zeros(backend, 2, 3, 4);
             Tensor output = encoding.addTo(input)) {
            assertArrayEquals(new long[]{2, 3, 4}, output.shape().dims());
            float[] values = output.toFloatArray();
            assertArrayEquals(
                    java.util.Arrays.copyOfRange(values, 0, 12),
                    java.util.Arrays.copyOfRange(values, 12, 24),
                    1.0e-7f);
        } finally {
            backend.close();
        }
    }

    @Test
    void rejectsUnsupportedRankAndFeatureWidth() {
        CpuBackend backend = new CpuBackend();
        SinusoidalPositionEncoding encoding = new SinusoidalPositionEncoding(16, 4);
        try (Tensor rankOne = TensorFactory.zeros(backend, 4);
             Tensor wrongWidth = TensorFactory.zeros(backend, 3, 8)) {
            assertThrows(IllegalArgumentException.class, () -> encoding.addTo(rankOne));
            assertThrows(IllegalArgumentException.class, () -> encoding.addTo(wrongWidth));
        } finally {
            backend.close();
        }
    }
}
