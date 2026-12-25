package tech.kayys.aljabr.core.nn;

import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class LayerNormTest {
    @Test
    void rejectsNonPositiveOrNonFiniteEpsilonForInitializedParameters() {
        try (CpuBackend backend = new CpuBackend()) {
            assertThrows(IllegalArgumentException.class,
                    () -> new LayerNorm(backend, new long[] {4}, 0.0f, true));
            assertThrows(IllegalArgumentException.class,
                    () -> new LayerNorm(backend, new long[] {4}, -1.0f, true));
            assertThrows(IllegalArgumentException.class,
                    () -> new LayerNorm(backend, new long[] {4}, Float.NaN, true));
            assertThrows(IllegalArgumentException.class,
                    () -> new LayerNorm(backend, new long[] {4}, Float.POSITIVE_INFINITY, true));
        }
    }

    @Test
    void rejectsNonPositiveOrNonFiniteEpsilonForCheckpointParameters() {
        try (CpuBackend backend = new CpuBackend();
                Tensor weight = TensorFactory.ones(backend, 4)) {
            assertThrows(IllegalArgumentException.class, () -> new LayerNorm(weight, null, 0.0f));
            assertThrows(IllegalArgumentException.class, () -> new LayerNorm(weight, null, Float.NaN));
        }
    }
}
