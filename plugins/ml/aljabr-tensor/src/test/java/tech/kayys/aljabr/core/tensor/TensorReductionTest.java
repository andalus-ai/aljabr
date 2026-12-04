package tech.kayys.aljabr.core.tensor;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.backend.ComputeBackend;

class TensorReductionTest {
    @Test
    void globalMaxBackwardRoutesGradientToFirstWinningElement() {
        ComputeBackend backend = new CpuBackend();
        Tensor input = TensorFactory.of(new float[] {1f, 5f, 5f, 2f}, backend, 2, 2);
        input.setRequiresGrad(true);
        Tensor maximum = input.max();
        try {
            assertArrayEquals(new float[] {5f}, maximum.toFloatArray(), 0f);
            maximum.backward();
            assertArrayEquals(new float[] {0f, 1f, 0f, 0f},
                    input.grad().toFloatArray(), 1.0e-6f);
        } finally {
            maximum.release();
            input.release();
            backend.close();
        }
    }

    @Test
    void sumSupportsPositiveAndNegativeAxesWithBothShapePolicies() {
        ComputeBackend backend = new CpuBackend();
        Tensor input = TensorFactory.of(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, backend, 2, 3);
        Tensor axisZero = input.sum(0, false);
        Tensor axisOne = input.sum(-1, true);
        try {
            assertArrayEquals(new long[] {3}, axisZero.shape().dims());
            assertArrayEquals(new float[] {5f, 7f, 9f}, axisZero.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new long[] {2, 1}, axisOne.shape().dims());
            assertArrayEquals(new float[] {6f, 15f}, axisOne.toFloatArray(), 1.0e-6f);
        } finally {
            axisZero.release();
            axisOne.release();
            input.release();
            backend.close();
        }
    }

    @Test
    void meanSupportsPositiveAndNegativeAxesWithBothShapePolicies() {
        ComputeBackend backend = new CpuBackend();
        Tensor input = TensorFactory.of(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, backend, 2, 3);
        Tensor axisZero = input.mean(0, false);
        Tensor axisOne = input.mean(-1, true);
        try {
            assertArrayEquals(new long[] {3}, axisZero.shape().dims());
            assertArrayEquals(new float[] {2.5f, 3.5f, 4.5f}, axisZero.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new long[] {2, 1}, axisOne.shape().dims());
            assertArrayEquals(new float[] {2f, 5f}, axisOne.toFloatArray(), 1.0e-6f);
        } finally {
            axisZero.release();
            axisOne.release();
            input.release();
            backend.close();
        }
    }

    @Test
    void axisReductionRejectsOutOfRangeAxes() {
        ComputeBackend backend = new CpuBackend();
        Tensor input = TensorFactory.of(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, backend, 2, 3);
        try {
            assertThrows(IllegalArgumentException.class, () -> input.sum(2, false));
            assertThrows(IllegalArgumentException.class, () -> input.sum(-3, false));
            assertThrows(IllegalArgumentException.class, () -> input.mean(2, true));
            assertThrows(IllegalArgumentException.class, () -> input.mean(-3, true));
        } finally {
            input.release();
            backend.close();
        }
    }

    @Test
    void axisReductionRejectsScalarInputs() {
        ComputeBackend backend = new CpuBackend();
        Tensor scalar = TensorFactory.of(new float[] {7f}, backend, new long[0]);
        try {
            assertThrows(IllegalArgumentException.class, () -> scalar.sum(0, false));
            assertThrows(IllegalArgumentException.class, () -> scalar.mean(-1, false));
        } finally {
            scalar.release();
            backend.close();
        }
    }

    @Test
    void maxReturnsSingleElementGlobalReduction() {
        ComputeBackend backend = new CpuBackend();
        Tensor input = TensorFactory.of(new float[] {1f, 7f, 3f, 7f, -2f, 4f}, backend, 2, 3);
        Tensor maximum = input.max();
        try {
            assertArrayEquals(new long[] {1}, maximum.shape().dims());
            assertArrayEquals(new float[] {7f}, maximum.toFloatArray(), 1.0e-6f);
        } finally {
            maximum.release();
            input.release();
            backend.close();
        }
    }

    @Test
    void maxRejectsEmptyInput() {
        ComputeBackend backend = new CpuBackend();
        Tensor empty = TensorFactory.of(new float[0], backend, 0);
        try {
            assertThrows(IllegalArgumentException.class, empty::max);
        } finally {
            empty.release();
            backend.close();
        }
    }

    @Test
    void maxAutogradFailsExplicitlyUntilWinningIndexContractExists() {
        ComputeBackend backend = new CpuBackend();
        Tensor input = TensorFactory.of(new float[] {1f, 5f, 2f}, backend, 3);
        input.setRequiresGrad(true);
        Tensor maximum = input.max();
        try {
            assertThrows(UnsupportedOperationException.class, maximum::backward);
        } finally {
            maximum.release();
            input.release();
            backend.close();
        }
    }

    @Test
    void meanRejectsEmptyInput() {
        ComputeBackend backend = new CpuBackend();
        Tensor empty = TensorFactory.of(new float[0], backend, 0);
        try {
            assertThrows(IllegalArgumentException.class, empty::mean);
        } finally {
            empty.release();
            backend.close();
        }
    }
}
