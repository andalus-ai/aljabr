package tech.kayys.aljabr.core.nn;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class BatchNorm2dShapeTest {
    @Test
    void normalizesRankFourInput() {
        try (CpuBackend backend = new CpuBackend();
                BatchNorm2d norm = new BatchNorm2d(backend, 1, 1e-5f, 0.1f, false, false)) {
            Tensor input = TensorFactory.of(new float[] {1, 3, 1, 3}, backend, 2, 1, 1, 2);
            try {
                Tensor output = norm.forward(input);
                try {
                    assertArrayEquals(new float[] {-1, 1, -1, 1}, output.toFloatArray(), 1e-4f);
                } finally {
                    output.release();
                }
            } finally {
                input.release();
            }
        }
    }

    @Test
    void rejectsWrongRankAndChannelsEvenWithoutAffineOrStatistics() {
        try (CpuBackend backend = new CpuBackend();
                BatchNorm2d norm = new BatchNorm2d(backend, 2, 1e-5f, 0.1f, false, false)) {
            Tensor rankThree = TensorFactory.of(new float[] {1, 2}, backend, 1, 2, 1);
            Tensor wrongChannels = TensorFactory.of(new float[] {1, 2}, backend, 1, 1, 1, 2);
            try {
                assertThrows(IllegalArgumentException.class, () -> norm.forward(rankThree));
                assertThrows(IllegalArgumentException.class, () -> norm.forward(wrongChannels));
            } finally {
                rankThree.release();
                wrongChannels.release();
            }
        }
    }
}
