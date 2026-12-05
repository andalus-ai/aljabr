package tech.kayys.aljabr.core.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class RMSNormTest {
    @Test
    void normalizesEachFinalAxisVectorAndAppliesCheckpointScale() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor weight = TensorFactory.of(new float[]{2.0f, 0.5f}, backend, 2);
            try (RMSNorm norm = new RMSNorm(weight, 1.0e-6f);
                 Tensor input = TensorFactory.of(new float[]{3.0f, 4.0f, 0.0f, 2.0f}, backend, 2, 2);
                 Tensor output = norm.forward(input)) {
                float firstScale = (float) (1.0 / Math.sqrt(12.5 + 1.0e-6));
                float secondScale = (float) (1.0 / Math.sqrt(2.0 + 1.0e-6));
                assertArrayEquals(new float[]{
                        3.0f * firstScale * 2.0f, 4.0f * firstScale * 0.5f,
                        0.0f, 2.0f * secondScale * 0.5f
                }, output.toFloatArray(), 1.0e-5f);
                assertEquals(2, norm.dim());
                assertEquals(1.0e-6f, norm.eps());
                assertEquals(2, norm.normalizedSize());
                assertEquals(1.0e-6f, norm.epsilon());
            }
        }
    }

    @Test
    void supportsLegacyAndExplicitBackendInitializedParameters() {
        try (CpuBackend backend = new CpuBackend();
             RMSNorm norm = new RMSNorm(backend, 4, 1.0e-6f);
             Tensor input = TensorFactory.ones(backend, 2, 4);
             Tensor output = norm.forward(input)) {
            assertEquals(4, norm.dim());
            assertEquals(1.0e-6f, norm.eps());
            assertArrayEquals(input.toFloatArray(), output.toFloatArray(), 1.0e-5f);
        }
    }

    @Test
    void rejectsInputWithWrongFinalDimension() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor weight = TensorFactory.ones(backend, 4);
            try (RMSNorm norm = new RMSNorm(weight, 1.0e-6f);
                 Tensor input = TensorFactory.ones(backend, 2, 3)) {
                assertThrows(IllegalArgumentException.class, () -> norm.forward(input));
            }
        }
    }

    @Test
    void rejectsNonPositiveOrNonFiniteEpsilon() {
        try (CpuBackend backend = new CpuBackend();
             Tensor weight = TensorFactory.ones(backend, 4)) {
            assertThrows(IllegalArgumentException.class, () -> new RMSNorm(weight, 0.0f));
            assertThrows(IllegalArgumentException.class, () -> new RMSNorm(weight, Float.NaN));
        }
    }
}
