package tech.kayys.aljabr.autograd.nn;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Central finite-difference checks for causal, padding-masked, and multi-head attention. */
class DifferentiableAttentionAdvancedFiniteDifferenceTest {

    @Test
    void causalAttentionMatchesFiniteDifferencesAndBlocksFutureGradients() {
        CpuBackend backend = new CpuBackend();
        // Q, K, V: [3, 2]
        float[] q = { 0.3f, -0.5f, 0.2f, 0.6f, -0.4f, 0.1f };
        float[] k = { 0.4f, 0.2f, -0.3f, 0.5f, 0.1f, -0.6f };
        float[] v = { 0.7f, -0.2f, 0.3f, 0.8f, -0.5f, 0.4f };
        float[] dq = { 0.1f, -0.1f, 0.15f, -0.05f, 0.08f, 0.12f };
        float[] dk = { -0.1f, 0.08f, 0.12f, -0.15f, 0.05f, 0.1f };
        float[] dv = { 0.1f, 0.05f, -0.1f, 0.12f, -0.08f, 0.06f };
        float eps = 1.0e-3f;

        Tensor qt = TensorFactory.of(q, backend, 3, 2);
        Tensor kt = TensorFactory.of(k, backend, 3, 2);
        Tensor vt = TensorFactory.of(v, backend, 3, 2);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable qv = ctx.variable(qt, true);
            Variable kv = ctx.variable(kt, true);
            Variable vv = ctx.variable(vt, true);
            Variable out = DifferentiableAttention.causalScaledDotProduct(qv, kv, vv);
            out.mul(out).sum().backward();

            float[] qg = qv.grad().toFloatArray();
            float[] kg = kv.grad().toFloatArray();
            float[] vg = vv.grad().toFloatArray();
            for (float val : qg) assertTrue(Float.isFinite(val));
            for (float val : kg) assertTrue(Float.isFinite(val));
            for (float val : vg) assertTrue(Float.isFinite(val));

            float analytic = dot(qg, dq) + dot(kg, dk) + dot(vg, dv);
            float upper = causalAttnLoss(
                    perturb(q, dq, eps), perturb(k, dk, eps), perturb(v, dv, eps), 3, 2, null);
            float lower = causalAttnLoss(
                    perturb(q, dq, -eps), perturb(k, dk, -eps), perturb(v, dv, -eps), 3, 2, null);
            assertEquals((upper - lower) / (2.0f * eps), analytic, 6.0e-3f,
                    "causal attention directional derivative should match central differences");
        } finally {
            vt.release();
            kt.release();
            qt.release();
            backend.close();
        }
    }

    @Test
    void keyPaddingMaskZerosGradientOnPaddedTokens() {
        CpuBackend backend = new CpuBackend();
        // Q: [2, 2], K: [3, 2], V: [3, 2], token 2 is padded.
        float[] q = { 0.4f, -0.3f, -0.2f, 0.5f };
        float[] k = { 0.2f, 0.7f, -0.4f, 0.3f, 0.9f, -0.8f };
        float[] v = { 0.5f, -0.1f, 0.2f, 0.6f, 10.0f, -10.0f };
        boolean[] valid = { true, true, false };

        Tensor qt = TensorFactory.of(q, backend, 2, 2);
        Tensor kt = TensorFactory.of(k, backend, 3, 2);
        Tensor vt = TensorFactory.of(v, backend, 3, 2);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable qv = ctx.variable(qt, true);
            Variable kv = ctx.variable(kt, true);
            Variable vv = ctx.variable(vt, true);
            Variable padMask = DifferentiableAttention.createKeyPaddingMask(valid, backend, ctx);
            Variable out = DifferentiableAttention.scaledDotProduct(qv, kv, vv, padMask, false);
            out.mul(out).sum().backward();

            float[] kg = kv.grad().toFloatArray();
            float[] vg = vv.grad().toFloatArray();
            // Padded token index 2 (offsets 4, 5) must receive zero gradient.
            assertEquals(0.0f, kg[4], 1.0e-6f);
            assertEquals(0.0f, kg[5], 1.0e-6f);
            assertEquals(0.0f, vg[4], 1.0e-6f);
            assertEquals(0.0f, vg[5], 1.0e-6f);
        } finally {
            vt.release();
            kt.release();
            qt.release();
            backend.close();
        }
    }

    @Test
    void multiHeadAttentionForwardAndBackwardWithBatchedPaddingMask() {
        CpuBackend backend = new CpuBackend();
        // [B=1, S=2, E=4], numHeads=2 -> headDim=2
        float[] x = { 0.3f, -0.2f, 0.5f, 0.1f, -0.4f, 0.6f, -0.1f, 0.2f };
        float[] wq = identity4();
        float[] wk = identity4();
        float[] wv = identity4();
        float[] wo = identity4();

        Tensor xt = TensorFactory.of(x, backend, 1, 2, 4);
        Tensor wqt = TensorFactory.of(wq, backend, 4, 4);
        Tensor wkt = TensorFactory.of(wk, backend, 4, 4);
        Tensor wvt = TensorFactory.of(wv, backend, 4, 4);
        Tensor wot = TensorFactory.of(wo, backend, 4, 4);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable xv = ctx.variable(xt, true);
            Variable wqv = ctx.variable(wqt, true);
            Variable wkv = ctx.variable(wkt, true);
            Variable wvv = ctx.variable(wvt, true);
            Variable wov = ctx.variable(wot, true);
            Variable mask = DifferentiableAttention.createBatchedKeyPaddingMask(
                    new boolean[][]{{ true, false }}, backend, ctx);
            Variable out = DifferentiableAttention.multiHeadAttention(
                    xv, xv, xv, wqv, wkv, wvv, wov, 2, mask, true);
            float[] values = out.value().toFloatArray();
            // With identity projections and key token 1 masked, both output rows equal token 0.
            for (int row = 0; row < 2; row++) {
                for (int d = 0; d < 4; d++) {
                    assertEquals(x[d], values[row * 4 + d], 1.0e-5f);
                }
            }
            out.mul(out).sum().backward();
            for (float g : xv.grad().toFloatArray()) assertTrue(Float.isFinite(g));
            for (float g : wqv.grad().toFloatArray()) assertTrue(Float.isFinite(g));
            for (float g : wov.grad().toFloatArray()) assertTrue(Float.isFinite(g));
        } finally {
            wot.release();
            wvt.release();
            wkt.release();
            wqt.release();
            xt.release();
            backend.close();
        }
    }

    private static float[] identity4() {
        return new float[]{
                1, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 1, 0,
                0, 0, 0, 1
        };
    }

    private static float causalAttnLoss(
            float[] q, float[] k, float[] v, int seq, int dim, boolean[] valid) {
        double invScale = 1.0 / Math.sqrt(dim);
        double loss = 0.0;
        for (int i = 0; i < seq; i++) {
            double[] scores = new double[seq];
            double maxScore = Double.NEGATIVE_INFINITY;
            for (int j = 0; j < seq; j++) {
                if (j > i || (valid != null && !valid[j])) {
                    scores[j] = DifferentiableAttention.MASK_FILL_VALUE;
                } else {
                    double dot = 0.0;
                    for (int d = 0; d < dim; d++) dot += (double) q[i * dim + d] * k[j * dim + d];
                    scores[j] = dot * invScale;
                }
                maxScore = Math.max(maxScore, scores[j]);
            }
            double[] weights = new double[seq];
            double sum = 0.0;
            for (int j = 0; j < seq; j++) {
                weights[j] = Math.exp(scores[j] - maxScore);
                sum += weights[j];
            }
            for (int d = 0; d < dim; d++) {
                double o = 0.0;
                for (int j = 0; j < seq; j++) o += (weights[j] / sum) * v[j * dim + d];
                loss += o * o;
            }
        }
        return (float) loss;
    }

    private static float[] perturb(float[] v, float[] d, float s) {
        float[] out = new float[v.length];
        for (int i = 0; i < v.length; i++) out[i] = v[i] + s * d[i];
        return out;
    }

    private static float dot(float[] a, float[] b) {
        float s = 0.0f;
        for (int i = 0; i < a.length; i++) s += a[i] * b[i];
        return s;
    }
}
