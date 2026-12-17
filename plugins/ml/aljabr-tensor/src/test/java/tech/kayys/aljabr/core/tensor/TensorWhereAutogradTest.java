package tech.kayys.aljabr.core.tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;

class TensorWhereAutogradTest {

    @Test
    void binaryWhereBroadcastsMaskAndRoutesGradientsToSelectedValues() {
        CpuBackend backend = new CpuBackend();
        Tensor condition = TensorFactory.of(new byte[] { 1, 0 }, backend, DType.I8, 2, 1);
        Tensor selected = TensorFactory.of(new float[] { 10, 20, 30, 40 }, backend, 2, 2);
        Tensor otherwise = TensorFactory.of(new float[] { 1, 2, 3, 4 }, backend, 2, 2);
        selected.setRequiresGrad(true);
        otherwise.setRequiresGrad(true);

        Tensor output = TensorOps.where(condition, selected, otherwise);
        Tensor loss = output.sum();
        try {
            assertArrayEquals(new float[] { 10, 20, 3, 4 }, output.toFloatArray(), 1.0e-6f);
            loss.backward();
            assertArrayEquals(new float[] { 1, 1, 0, 0 }, selected.grad().toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[] { 0, 0, 1, 1 }, otherwise.grad().toFloatArray(), 1.0e-6f);
            assertEquals(null, condition.grad(), "binary masks must not receive gradients");
        } finally {
            loss.release();
            output.release();
            condition.release();
            selected.release();
            otherwise.release();
            backend.close();
        }
    }

    @Test
    void binaryWhereRejectsNonBinaryMaskValuesAndNonByteMasks() {
        CpuBackend backend = new CpuBackend();
        Tensor selected = TensorFactory.of(new float[] { 10, 20 }, backend, 2);
        Tensor otherwise = TensorFactory.of(new float[] { 1, 2 }, backend, 2);
        Tensor invalidValues = TensorFactory.of(new byte[] { 0, 2 }, backend, DType.I8, 2);
        Tensor wrongType = TensorFactory.of(new int[] { 0, 1 }, backend, 2);
        try {
            assertThrows(IllegalArgumentException.class,
                    () -> TensorOps.where(invalidValues, selected, otherwise));
            assertThrows(IllegalArgumentException.class,
                    () -> TensorOps.where(wrongType, selected, otherwise));
        } finally {
            invalidValues.release();
            wrongType.release();
            selected.release();
            otherwise.release();
            backend.close();
        }
    }
}
