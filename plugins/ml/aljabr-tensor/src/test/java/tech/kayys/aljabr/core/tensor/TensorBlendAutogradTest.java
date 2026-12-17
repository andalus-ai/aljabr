package tech.kayys.aljabr.core.tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;

class TensorBlendAutogradTest {

    @Test
    void fusedBlendBroadcastsAlphaAndPropagatesAllThreeGradients() {
        CpuBackend backend = new CpuBackend();
        Tensor alpha = TensorFactory.of(new float[] { 0.0f, 0.5f, 1.0f }, backend, 3);
        Tensor edited = TensorFactory.of(
                new float[] { 10, 20, 30, 40, 50, 60 }, backend, 2, 3);
        Tensor original = TensorFactory.of(
                new float[] { 1, 2, 3, 4, 5, 6 }, backend, 2, 3);
        alpha.setRequiresGrad(true);
        edited.setRequiresGrad(true);
        original.setRequiresGrad(true);
        Tensor blended = TensorOps.blend(alpha, edited, original);
        Tensor loss = blended.sum();

        try {
            assertArrayEquals(new float[] { 1, 11, 30, 4, 27.5f, 60 },
                    blended.toFloatArray(), 1.0e-6f);
            loss.backward();
            assertArrayEquals(new float[] { 45, 63, 81 },
                    alpha.grad().toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[] { 0, 0.5f, 1, 0, 0.5f, 1 },
                    edited.grad().toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[] { 1, 0.5f, 0, 1, 0.5f, 0 },
                    original.grad().toFloatArray(), 1.0e-6f);
        } finally {
            loss.release();
            blended.release();
            alpha.release();
            edited.release();
            original.release();
            backend.close();
        }
    }

    @Test
    void cpuBlendReadsNonContiguousAndOffsetViewsLogically() {
        CpuBackend backend = new CpuBackend();
        Tensor editedBase = TensorFactory.of(
                new float[] { 1, 2, 3, 4, 5, 6 }, backend, 2, 3);
        Tensor edited = editedBase.transpose(0, 1);
        Tensor originalBase = TensorFactory.of(
                new float[] { 10, 11, 12, 20, 21, 22, 30, 31, 32 }, backend, 3, 3);
        Tensor original = originalBase.slice(new long[] { 0, 1 }, new long[] { 3, 2 });
        Tensor alpha = TensorFactory.of(new float[] { 0, 0.5f, 1 }, backend, 3, 1);
        try {
            Tensor blended = TensorOps.blend(alpha, edited, original);
            try {
                assertArrayEquals(new float[] { 11, 12, 11.5f, 13.5f, 3, 6 },
                        blended.toFloatArray(), 1.0e-6f);
            } finally {
                blended.release();
            }
        } finally {
            alpha.release();
            original.release();
            originalBase.release();
            edited.release();
            editedBase.release();
            backend.close();
        }
    }

    @Test
    void cpuBlendRejectsNonFiniteAndOutOfRangeAlpha() {
        CpuBackend backend = new CpuBackend();
        Tensor edited = TensorFactory.of(new float[] { 2, 4 }, backend, 2);
        Tensor original = TensorFactory.of(new float[] { 1, 3 }, backend, 2);
        Tensor tooLarge = TensorFactory.of(new float[] { 0.5f, 1.1f }, backend, 2);
        Tensor notFinite = TensorFactory.of(new float[] { 0.5f, Float.NaN }, backend, 2);
        try {
            assertThrows(IllegalArgumentException.class,
                    () -> TensorOps.blend(tooLarge, edited, original));
            assertThrows(IllegalArgumentException.class,
                    () -> TensorOps.blend(notFinite, edited, original));
        } finally {
            tooLarge.release();
            notFinite.release();
            edited.release();
            original.release();
            backend.close();
        }
    }
}
