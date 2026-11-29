package tech.kayys.aljabr.core.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class GEGLUTest {

    @Test
    void preservesLeadingDimensionsAndProjectsToHiddenWidth() {
        CpuBackend backend = new CpuBackend();
        try (GEGLU geglu = new GEGLU(backend, 8, 16)) {
            Tensor input = TensorFactory.of(new float[48], backend, 2, 3, 8);
            Tensor output = null;
            try {
                output = geglu.forward(input);
                assertEquals(2, output.shape().dim(0));
                assertEquals(3, output.shape().dim(1));
                assertEquals(16, output.shape().dim(2));
                assertEquals(backend, output.backend());
                assertEquals(16, geglu.hiddenDim());
            } finally {
                if (output != null) output.release();
                input.release();
            }
        }
    }

    @Test
    void rejectsInvalidInputWidthAndDimensions() {
        CpuBackend backend = new CpuBackend();
        assertThrows(IllegalArgumentException.class, () -> new GEGLU(backend, 0, 16));
        try (GEGLU geglu = new GEGLU(backend, 8, 16)) {
            Tensor input = TensorFactory.of(new float[21], backend, 1, 3, 7);
            try {
                assertThrows(IllegalArgumentException.class, () -> geglu.forward(input));
            } finally {
                input.release();
            }
        }
    }
}
