package tech.kayys.aljabr.core.nn;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class BatchNorm1dTest {

    @Test
    void normalizesRankTwoAndUpdatesRunningStatistics() {
        try (CpuBackend backend = new CpuBackend();
                BatchNorm1d norm = new BatchNorm1d(backend, 2, 1e-5f, 1f, true, true)) {
            Tensor input = TensorFactory.of(new float[] {1, 2, 3, 6}, backend, 2, 2);
            try {
                Tensor output = norm.forward(input);
                try {
                    assertNotSame(input, output);
                    assertArrayEquals(new float[] {-1, -1, 1, 1}, output.toFloatArray(), 1e-4f);
                    assertArrayEquals(new float[] {2, 4},
                            norm.namedBuffers().get("running_mean").toFloatArray(), 1e-5f);
                    assertArrayEquals(new float[] {2, 8},
                            norm.namedBuffers().get("running_var").toFloatArray(), 1e-5f);
                } finally {
                    output.release();
                }
            } finally {
                input.release();
            }
        }
    }

    @Test
    void normalizesRankThreeWithoutAffineOrRunningStatistics() {
        try (CpuBackend backend = new CpuBackend();
                BatchNorm1d norm = new BatchNorm1d(backend, 1, 1e-5f, 0.1f, false, false)) {
            Tensor input = TensorFactory.of(new float[] {1, 3, 1, 3}, backend, 2, 1, 2);
            try {
                Tensor output = norm.forward(input);
                try {
                    assertArrayEquals(new float[] {-1, 1, -1, 1}, output.toFloatArray(), 1e-4f);
                    assertTrue(norm.stateDict().isEmpty());
                } finally {
                    output.release();
                }
            } finally {
                input.release();
            }
        }
    }

    @Test
    void inferenceUsesRunningStatistics() {
        try (CpuBackend backend = new CpuBackend();
                BatchNorm1d norm = new BatchNorm1d(backend, 1, 1e-5f, 1f, false, true)) {
            Tensor trainingInput = TensorFactory.of(new float[] {1, 3}, backend, 2, 1);
            Tensor inferenceInput = TensorFactory.of(new float[] {2, 4}, backend, 2, 1);
            try {
                Tensor trained = norm.forward(trainingInput);
                trained.release();
                norm.eval();
                Tensor output = norm.forward(inferenceInput);
                try {
                    float v = (float) (2 / Math.sqrt(2 + 1e-5));
                    assertArrayEquals(new float[] {0, v}, output.toFloatArray(), 1e-5f);
                } finally {
                    output.release();
                }
            } finally {
                trainingInput.release();
                inferenceInput.release();
            }
        }
    }

    @Test
    void rejectsInvalidConfigurationAndInputShapes() {
        assertThrows(IllegalArgumentException.class, () -> new BatchNorm1d(null, 0));
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm1d(null, 2, Float.NaN, 0.1f, false, false));
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm1d(null, 2, 1e-5f, 1.1f, false, false));
        try (CpuBackend backend = new CpuBackend();
                BatchNorm1d norm = new BatchNorm1d(backend, 2)) {
            Tensor rankOne = TensorFactory.of(new float[] {1, 2}, backend, 2);
            Tensor wrongChannels = TensorFactory.of(new float[] {1, 2, 3}, backend, 1, 3);
            Tensor rankFour = TensorFactory.of(new float[] {1, 2}, backend, 1, 2, 1, 1);
            try {
                assertThrows(IllegalArgumentException.class, () -> norm.forward(rankOne));
                assertThrows(IllegalArgumentException.class, () -> norm.forward(wrongChannels));
                assertThrows(IllegalArgumentException.class, () -> norm.forward(rankFour));
            } finally {
                rankOne.release();
                wrongChannels.release();
                rankFour.release();
            }
        }
    }
}
