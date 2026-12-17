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
    void cpuCastsF32ToFloat16AndBackWithExpectedPrecision() {
        CpuBackend backend = new CpuBackend();
        Tensor source = TensorFactory.of(
                new float[] { 1.0f, -2.5f, 0.33325195f, 0.00006103515625f, 0.000000059604645f },
                backend, 5);
        try {
            Tensor lowPrecision = source.cast(DType.F16);
            try {
                assertEquals(DType.F16, lowPrecision.dtype());
                Tensor restored = lowPrecision.cast(DType.F32);
                try {
                    float[] actual = restored.toFloatArray();
                    float[] expected = source.toFloatArray();
                    for (int i = 0; i < expected.length; i++) {
                        assertEquals(expected[i], actual[i], Math.max(1.0e-7f, Math.abs(expected[i]) * 0.001f));
                    }
                } finally {
                    restored.release();
                }
            } finally {
                lowPrecision.release();
            }
        } finally {
            source.release();
            backend.close();
        }
    }

    @Test
    void cpuCastsF32ToBFloat16AndBackWithExpectedPrecision() {
        CpuBackend backend = new CpuBackend();
        Tensor source = TensorFactory.of(
                new float[] { 1.0f, -2.5f, 0.33325195f, 123.75f, Float.POSITIVE_INFINITY, Float.NaN },
                backend, 6);
        try {
            Tensor lowPrecision = source.cast(DType.BF16);
            try {
                assertEquals(DType.BF16, lowPrecision.dtype());
                Tensor restored = lowPrecision.cast(DType.F32);
                try {
                    float[] actual = restored.toFloatArray();
                    float[] expected = source.toFloatArray();
                    for (int i = 0; i < 4; i++) {
                        assertEquals(expected[i], actual[i], Math.max(0.01f, Math.abs(expected[i]) * 0.01f));
                    }
                    assertEquals(Float.POSITIVE_INFINITY, actual[4]);
                    org.junit.jupiter.api.Assertions.assertTrue(Float.isNaN(actual[5]));
                } finally {
                    restored.release();
                }
            } finally {
                lowPrecision.release();
            }
        } finally {
            source.release();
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

    @Test
    void cpuBlendSupportsF16AndBFloat16WithF32Accumulation() {
        CpuBackend backend = new CpuBackend();
        Tensor alphaF32 = TensorFactory.of(new float[] { 0.0f, 0.5f, 1.0f }, backend, 3);
        Tensor editedF32 = TensorFactory.of(new float[] { 10, 20, 30, 40, 50, 60 }, backend, 2, 3);
        Tensor originalF32 = TensorFactory.of(new float[] { 1, 2, 3, 4, 5, 6 }, backend, 2, 3);
        Tensor alphaF16 = alphaF32.cast(DType.F16);
        Tensor editedF16 = editedF32.cast(DType.F16);
        Tensor originalF16 = originalF32.cast(DType.F16);
        Tensor alphaBF16 = alphaF32.cast(DType.BF16);
        Tensor editedBF16 = editedF32.cast(DType.BF16);
        Tensor originalBF16 = originalF32.cast(DType.BF16);
        try {
            Tensor blendedF16 = TensorOps.blend(alphaF16, editedF16, originalF16);
            try {
                assertEquals(DType.F16, blendedF16.dtype());
                Tensor restored = blendedF16.cast(DType.F32);
                try {
                    assertArrayEquals(new float[] { 1, 11, 30, 4, 27.5f, 60 },
                            restored.toFloatArray(), 0.02f);
                } finally {
                    restored.release();
                }
            } finally {
                blendedF16.release();
            }

            Tensor blendedBF16 = TensorOps.blend(alphaBF16, editedBF16, originalBF16);
            try {
                assertEquals(DType.BF16, blendedBF16.dtype());
                Tensor restored = blendedBF16.cast(DType.F32);
                try {
                    assertArrayEquals(new float[] { 1, 11, 30, 4, 27.5f, 60 },
                            restored.toFloatArray(), 0.2f);
                } finally {
                    restored.release();
                }
            } finally {
                blendedBF16.release();
            }
        } finally {
            alphaF32.release();
            editedF32.release();
            originalF32.release();
            alphaF16.release();
            editedF16.release();
            originalF16.release();
            alphaBF16.release();
            editedBF16.release();
            originalBF16.release();
            backend.close();
        }
    }


    @Test
    void lowPrecisionBlendBackpropagatesF32GradientsForF16AndBFloat16() {
        CpuBackend backend = new CpuBackend();
        Tensor alphaBase = TensorFactory.of(new float[] { 0.0f, 0.5f, 1.0f }, backend, 3);
        Tensor editedBase = TensorFactory.of(
                new float[] { 10, 20, 30, 40, 50, 60 }, backend, 2, 3);
        Tensor originalBase = TensorFactory.of(
                new float[] { 1, 2, 3, 4, 5, 6 }, backend, 2, 3);
        try {
            for (DType dtype : new DType[] { DType.F16, DType.BF16 }) {
                Tensor alpha = alphaBase.cast(dtype);
                Tensor edited = editedBase.cast(dtype);
                Tensor original = originalBase.cast(dtype);
                alpha.setRequiresGrad(true);
                edited.setRequiresGrad(true);
                original.setRequiresGrad(true);
                try {
                    Tensor blended = TensorOps.blend(alpha, edited, original);
                    Tensor seed = TensorFactory.ones(backend, 2, 3);
                    try {
                        blended.backward(seed);
                        assertEquals(DType.F32, alpha.grad().dtype());
                        assertEquals(DType.F32, edited.grad().dtype());
                        assertEquals(DType.F32, original.grad().dtype());
                        assertArrayEquals(new float[] { 45, 63, 81 },
                                alpha.grad().toFloatArray(), 0.3f);
                        assertArrayEquals(new float[] { 0, 0.5f, 1, 0, 0.5f, 1 },
                                edited.grad().toFloatArray(), 0.01f);
                        assertArrayEquals(new float[] { 1, 0.5f, 0, 1, 0.5f, 0 },
                                original.grad().toFloatArray(), 0.01f);
                    } finally {
                        seed.release();
                        blended.release();
                    }
                } finally {
                    alpha.release();
                    edited.release();
                    original.release();
                }
            }
        } finally {
            alphaBase.release();
            editedBase.release();
            originalBase.release();
            backend.close();
        }
    }

}
