package tech.kayys.aljabr.autograd.nn;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies fully masked attention row semantics (strict zero output and zero
 * gradients) and broadcast validation for additive masks.
 */
class DifferentiableAttentionMaskedRowTest {

    @Test
    void allPaddingSequenceProducesZeroOutputAndZeroGradients() {
        try (CpuBackend backend = new CpuBackend()) {
            float[] q = { 0.4f, -0.3f, 0.2f, 0.7f, -0.5f, 0.6f }; // [2, 3]
            float[] k = { 0.1f, 0.5f, -0.2f, 0.3f, -0.4f, 0.8f, 0.2f, -0.1f, 0.4f }; // [3, 3]
            float[] v = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f }; // [3, 3]
            Tensor qt = TensorFactory.of(q, backend, 2, 3);
            Tensor kt = TensorFactory.of(k, backend, 3, 3);
            Tensor vt = TensorFactory.of(v, backend, 3, 3);
            try (AutogradContext ctx = new AutogradContext()) {
                Variable qv = ctx.variable(qt, true);
                Variable kv = ctx.variable(kt, true);
                Variable vv = ctx.variable(vt, true);
                Variable padMask = DifferentiableAttention.createKeyPaddingMask(
                        new boolean[]{ false, false, false }, backend, ctx);
                Variable out = DifferentiableAttention.scaledDotProduct(qv, kv, vv, padMask, false);
                assertAllZero("all-padding out", out.value().toFloatArray());
                out.sum().backward();
                assertAllZero("all-padding dQ", qv.grad().toFloatArray());
                assertAllZero("all-padding dK", kv.grad().toFloatArray());
                assertAllZero("all-padding dV", vv.grad().toFloatArray());
            } finally {
                vt.release();
                kt.release();
                qt.release();
            }
        }
    }

    @Test
    void causalPlusPaddingZerosFullyMaskedRowsOnly() {
        try (CpuBackend backend = new CpuBackend()) {
            // [1, 1, 3, 2]: q=0 can see k=0 (padded -> masked), q=1 can see k=0,1 (k=1 valid), q=2 can see k=0,1,2 (k=1,2 valid)
            float[] q = { 0.3f, -0.2f, 0.5f, 0.4f, -0.1f, 0.6f };
            float[] k = { 0.2f, 0.7f, -0.4f, 0.3f, 0.6f, -0.5f };
            float[] v = { 10.0f, 20.0f, 1.0f, 2.0f, 3.0f, 4.0f };
            Tensor qt = TensorFactory.of(q, backend, 1, 1, 3, 2);
            Tensor kt = TensorFactory.of(k, backend, 1, 1, 3, 2);
            Tensor vt = TensorFactory.of(v, backend, 1, 1, 3, 2);
            try (AutogradContext ctx = new AutogradContext()) {
                Variable qv = ctx.variable(qt, true);
                Variable kv = ctx.variable(kt, true);
                Variable vv = ctx.variable(vt, true);
                Variable padMask = DifferentiableAttention.createBatchedKeyPaddingMask(
                        new boolean[][]{{ false, true, true }}, backend, ctx);
                Variable out = DifferentiableAttention.scaledDotProduct(qv, kv, vv, padMask, true);
                float[] outVals = out.value().toFloatArray();
                // Row 0 is fully masked (only k=0 allowed by causal, and k=0 is padded)
                assertEquals(0.0f, outVals[0], 0.0f);
                assertEquals(0.0f, outVals[1], 0.0f);
                // Row 1 only sees k=1 -> exact V[1] = [1.0, 2.0]
                assertEquals(1.0f, outVals[2], 1.0e-5f);
                assertEquals(2.0f, outVals[3], 1.0e-5f);
                // Row 2 sees k=1,2 (finite, weighted average between [1,2] and [3,4])
                assertTrue(Float.isFinite(outVals[4]) && outVals[4] > 1.0f && outVals[4] < 3.0f);
                assertTrue(Float.isFinite(outVals[5]) && outVals[5] > 2.0f && outVals[5] < 4.0f);

                out.sum().backward();
                float[] dq = qv.grad().toFloatArray();
                assertEquals(0.0f, dq[0], 0.0f);
                assertEquals(0.0f, dq[1], 0.0f);
                assertAllFinite("causal+padding dQ", dq);
                assertAllFinite("causal+padding dK", kv.grad().toFloatArray());
                assertAllFinite("causal+padding dV", vv.grad().toFloatArray());
            } finally {
                vt.release();
                kt.release();
                qt.release();
            }
        }
    }

    @Test
    void causalAttentionWithQueryLongerThanKeyZerosLeadingRows() {
        try (CpuBackend backend = new CpuBackend()) {
            // Bottom-right aligned causal mask with seqQ=4, seqK=2 (offset=-2):
            // q=0 -> maxAllowedKey=-2 (all masked)
            // q=1 -> maxAllowedKey=-1 (all masked)
            // q=2 -> maxAllowedKey=0  (attends strictly to k=0)
            // q=3 -> maxAllowedKey=1  (attends to k=0, 1)
            float[] q = { 0.2f, -0.1f, 0.5f, 0.3f, -0.4f, 0.6f, 0.1f, -0.2f }; // [4, 2]
            float[] k = { 0.3f, 0.4f, -0.2f, 0.5f }; // [2, 2]
            float[] v = { 2.0f, 5.0f, 7.0f, 9.0f }; // [2, 2]
            Tensor qt = TensorFactory.of(q, backend, 4, 2);
            Tensor kt = TensorFactory.of(k, backend, 2, 2);
            Tensor vt = TensorFactory.of(v, backend, 2, 2);
            try (AutogradContext ctx = new AutogradContext()) {
                Variable qv = ctx.variable(qt, true);
                Variable kv = ctx.variable(kt, true);
                Variable vv = ctx.variable(vt, true);
                Variable out = DifferentiableAttention.scaledDotProduct(qv, kv, vv, null, true);
                float[] outVals = out.value().toFloatArray();
                assertEquals(0.0f, outVals[0], 0.0f);
                assertEquals(0.0f, outVals[1], 0.0f);
                assertEquals(0.0f, outVals[2], 0.0f);
                assertEquals(0.0f, outVals[3], 0.0f);
                assertEquals(2.0f, outVals[4], 1.0e-5f);
                assertEquals(5.0f, outVals[5], 1.0e-5f);
                assertTrue(Float.isFinite(outVals[6]) && outVals[6] > 2.0f && outVals[6] < 7.0f);
                assertTrue(Float.isFinite(outVals[7]) && outVals[7] > 5.0f && outVals[7] < 9.0f);

                out.sum().backward();
                float[] dq = qv.grad().toFloatArray();
                assertEquals(0.0f, dq[0], 0.0f);
                assertEquals(0.0f, dq[1], 0.0f);
                assertEquals(0.0f, dq[2], 0.0f);
                assertEquals(0.0f, dq[3], 0.0f);
                assertAllFinite("seqQ>seqK dK", kv.grad().toFloatArray());
                assertAllFinite("seqQ>seqK dV", vv.grad().toFloatArray());
            } finally {
                vt.release();
                kt.release();
                qt.release();
            }
        }
    }

    @Test
    void rejectsNonBroadcastableAdditiveMaskDimensions() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor qt = TensorFactory.of(new float[12], backend, 2, 1, 3, 2);
            Tensor kt = TensorFactory.of(new float[12], backend, 2, 1, 3, 2);
            Tensor vt = TensorFactory.of(new float[12], backend, 2, 1, 3, 2);
            Tensor badSeqMask = TensorFactory.of(new float[6], backend, 1, 1, 2, 3);
            Tensor badBatchMask = TensorFactory.of(new float[9], backend, 3, 1, 1, 3);
            try (AutogradContext ctx = new AutogradContext()) {
                Variable qv = ctx.variable(qt, false);
                Variable kv = ctx.variable(kt, false);
                Variable vv = ctx.variable(vt, false);
                assertThrows(IllegalArgumentException.class, () ->
                        DifferentiableAttention.scaledDotProduct(
                                qv, kv, vv, ctx.constant(badSeqMask), false));
                assertThrows(IllegalArgumentException.class, () ->
                        DifferentiableAttention.scaledDotProduct(
                                qv, kv, vv, ctx.constant(badBatchMask), false));
            } finally {
                vt.release();
                kt.release();
                qt.release();
            }
        }
    }

    private static void assertAllZero(String label, float[] values) {
        for (int i = 0; i < values.length; i++) {
            assertEquals(0.0f, values[i], 0.0f, label + "[" + i + "] must be strictly 0.0f");
        }
    }

    private static void assertAllFinite(String label, float[] values) {
        for (int i = 0; i < values.length; i++) {
            assertTrue(Float.isFinite(values[i]), label + "[" + i + "] must be finite, got " + values[i]);
        }
    }
}
