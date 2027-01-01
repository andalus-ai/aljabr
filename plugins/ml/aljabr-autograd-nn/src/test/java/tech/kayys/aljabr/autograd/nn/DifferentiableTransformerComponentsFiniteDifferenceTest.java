package tech.kayys.aljabr.autograd.nn;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Central finite-difference verification for embedding lookup and attention. */
class DifferentiableTransformerComponentsFiniteDifferenceTest {

    @Test
    void embeddingGradientScatterAddsDuplicateIndices() {
        CpuBackend backend = new CpuBackend();
        float[] table = {
                0.1f, 0.2f, 0.3f,
                0.4f, 0.5f, 0.6f,
                0.7f, 0.8f, 0.9f
        }; // [3, 3]
        float[] dTable = {
                0.1f, -0.2f, 0.05f,
                -0.15f, 0.25f, -0.1f,
                0.2f, 0.1f, -0.05f
        };
        float eps = 1.0e-3f;
        int[] indices = { 2, 0, 2 }; // row 2 selected twice, row 1 unselected

        Tensor weightTensor = TensorFactory.of(table, backend, 3, 3);
        Tensor idxTensor = TensorFactory.of(indices, backend, 3);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable wv = ctx.variable(weightTensor, true);
            Variable out = new DifferentiableEmbedding(wv).forward(idxTensor);
            out.mul(out).sum().backward();

            float analytic = dot(wv.grad().toFloatArray(), dTable);
            float upper = embeddingLoss(perturb(table, dTable, eps), indices);
            float lower = embeddingLoss(perturb(table, dTable, -eps), indices);
            assertEquals((upper - lower) / (2.0f * eps), analytic, 5.0e-3f,
                    "embedding directional derivative should match central differences");
            // Unselected row 1 must have zero gradient.
            float[] grad = wv.grad().toFloatArray();
            assertEquals(0.0f, grad[3], 1.0e-6f);
            assertEquals(0.0f, grad[4], 1.0e-6f);
            assertEquals(0.0f, grad[5], 1.0e-6f);
        } finally {
            idxTensor.release();
            weightTensor.release();
            backend.close();
        }
    }

    @Test
    void embeddingRejectsNonRank2WeightsAndOutOfRangeIndices() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor badWeight = TensorFactory.of(new float[6], backend, 6);
            Tensor goodWeight = TensorFactory.of(new float[6], backend, 2, 3);
            Tensor negIdx = TensorFactory.of(new int[]{ -1 }, backend, 1);
            Tensor oobIdx = TensorFactory.of(new int[]{ 2 }, backend, 1);
            try (AutogradContext ctx = new AutogradContext()) {
                Variable badW = ctx.variable(badWeight, false);
                Variable goodW = ctx.variable(goodWeight, true);
                org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class,
                        () -> new DifferentiableEmbedding(badW));
                DifferentiableEmbedding emb = new DifferentiableEmbedding(goodW);
                org.junit.jupiter.api.Assertions.assertThrows(RuntimeException.class,
                        () -> emb.forward(negIdx));
                org.junit.jupiter.api.Assertions.assertThrows(RuntimeException.class,
                        () -> emb.forward(oobIdx));
            } finally {
                oobIdx.release();
                negIdx.release();
                goodWeight.release();
                badWeight.release();
            }
        }
    }

    @Test
    void scaledDotProductAttentionMatchesFiniteDifferences() {
        CpuBackend backend = new CpuBackend();
        // Q: [2, 3], K: [2, 3], V: [2, 2]
        float[] q = { 0.4f, -0.2f, 0.6f, -0.5f, 0.3f, 0.1f };
        float[] k = { 0.2f, 0.5f, -0.3f, -0.1f, 0.4f, 0.7f };
        float[] v = { 0.8f, -0.4f, 0.2f, 0.9f };
        float[] dq = { 0.1f, -0.15f, 0.2f, 0.05f, -0.1f, 0.12f };
        float[] dk = { -0.1f, 0.2f, -0.05f, 0.15f, -0.12f, 0.08f };
        float[] dv = { 0.1f, -0.2f, 0.15f, 0.05f };
        float eps = 1.0e-3f;

        Tensor qt = TensorFactory.of(q, backend, 2, 3);
        Tensor kt = TensorFactory.of(k, backend, 2, 3);
        Tensor vt = TensorFactory.of(v, backend, 2, 2);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable qv = ctx.variable(qt, true);
            Variable kv = ctx.variable(kt, true);
            Variable vv = ctx.variable(vt, true);
            Variable out = DifferentiableAttention.scaledDotProduct(qv, kv, vv);
            // Use weighted loss so softmax gradients are non-trivial.
            out.mul(out).sum().backward();

            float analytic = dot(qv.grad().toFloatArray(), dq)
                    + dot(kv.grad().toFloatArray(), dk)
                    + dot(vv.grad().toFloatArray(), dv);
            float upper = attentionLoss(
                    perturb(q, dq, eps), perturb(k, dk, eps), perturb(v, dv, eps));
            float lower = attentionLoss(
                    perturb(q, dq, -eps), perturb(k, dk, -eps), perturb(v, dv, -eps));
            assertEquals((upper - lower) / (2.0f * eps), analytic, 5.0e-3f,
                    "attention directional derivative should match central differences");
        } finally {
            vt.release();
            kt.release();
            qt.release();
            backend.close();
        }
    }

    private static float embeddingLoss(float[] table, int[] indices) {
        double s = 0.0;
        for (int idx : indices) {
            for (int c = 0; c < 3; c++) {
                double val = table[idx * 3 + c];
                s += val * val;
            }
        }
        return (float) s;
    }

    private static float attentionLoss(float[] q, float[] k, float[] v) {
        double invScale = 1.0 / Math.sqrt(3.0);
        double loss = 0.0;
        for (int i = 0; i < 2; i++) {
            double[] scores = new double[2];
            double maxScore = Double.NEGATIVE_INFINITY;
            for (int j = 0; j < 2; j++) {
                double dot = 0.0;
                for (int d = 0; d < 3; d++) dot += (double) q[i * 3 + d] * k[j * 3 + d];
                scores[j] = dot * invScale;
                maxScore = Math.max(maxScore, scores[j]);
            }
            double e0 = Math.exp(scores[0] - maxScore);
            double e1 = Math.exp(scores[1] - maxScore);
            double sum = e0 + e1;
            double w0 = e0 / sum;
            double w1 = e1 / sum;
            for (int d = 0; d < 2; d++) {
                double o = w0 * v[d] + w1 * v[2 + d];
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
