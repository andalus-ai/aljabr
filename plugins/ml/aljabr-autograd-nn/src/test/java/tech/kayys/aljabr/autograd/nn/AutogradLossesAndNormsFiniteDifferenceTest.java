package tech.kayys.aljabr.autograd.nn;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Central finite-difference checks for losses and differentiable norm layers. */
class AutogradLossesAndNormsFiniteDifferenceTest {

    @Test
    void mseAndMaeMatchFiniteDifferences() {
        CpuBackend backend = new CpuBackend();
        float[] pred = { 0.8f, -1.1f, 0.5f, 1.4f };
        float[] target = { 0.2f, -0.4f, 1.0f, 0.9f };
        float[] dpred = { 0.3f, -0.2f, 0.4f, -0.25f };
        float eps = 1.0e-3f;

        Tensor p = TensorFactory.of(pred, backend, 4);
        Tensor t = TensorFactory.of(target, backend, 4);
        try {
            try (AutogradContext ctx = new AutogradContext()) {
                Variable pv = ctx.variable(p, true);
                Variable tv = ctx.variable(t, false);
                AutogradLosses.mseLoss(pv, tv).backward();
                float analytic = dot(pv.grad().toFloatArray(), dpred);
                float upper = mse(perturb(pred, dpred, eps), target);
                float lower = mse(perturb(pred, dpred, -eps), target);
                assertEquals((upper - lower) / (2.0f * eps), analytic, 3.0e-3f, "MSE");
            }
            try (AutogradContext ctx = new AutogradContext()) {
                Variable pv = ctx.variable(p, true);
                Variable tv = ctx.variable(t, false);
                AutogradLosses.maeLoss(pv, tv).backward();
                float analytic = dot(pv.grad().toFloatArray(), dpred);
                float upper = mae(perturb(pred, dpred, eps), target);
                float lower = mae(perturb(pred, dpred, -eps), target);
                assertEquals((upper - lower) / (2.0f * eps), analytic, 3.0e-3f, "MAE");
            }
        } finally {
            t.release();
            p.release();
            backend.close();
        }
    }

    @Test
    void binaryCrossEntropyWithLogitsMatchesFiniteDifferences() {
        CpuBackend backend = new CpuBackend();
        float[] logits = { 0.0f, -1.2f, 0.4f, 1.6f };
        float[] targets = { 1.0f, 0.0f, 0.0f, 1.0f };
        float[] dlogits = { 0.25f, -0.35f, 0.15f, -0.2f };
        float eps = 1.0e-3f;

        Tensor l = TensorFactory.of(logits, backend, 4);
        Tensor y = TensorFactory.of(targets, backend, 4);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable lv = ctx.variable(l, true);
            Variable yv = ctx.variable(y, false);
            AutogradLosses.binaryCrossEntropyWithLogits(lv, yv).backward();
            float analytic = dot(lv.grad().toFloatArray(), dlogits);
            float upper = bceWithLogits(perturb(logits, dlogits, eps), targets);
            float lower = bceWithLogits(perturb(logits, dlogits, -eps), targets);
            assertEquals((upper - lower) / (2.0f * eps), analytic, 3.0e-3f, "BCEWithLogits");
        } finally {
            y.release();
            l.release();
            backend.close();
        }
    }

    @Test
    void binaryCrossEntropyWithLogitsHasCorrectGradientAtZeroAndStableExtremeValues() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor logits = TensorFactory.of(new float[] { 0.0f, 0.0f, 0.0f, -100.0f, 100.0f }, backend, 5);
            Tensor targets = TensorFactory.of(new float[] { 0.0f, 1.0f, 0.5f, 0.0f, 1.0f }, backend, 5);
            try (AutogradContext ctx = new AutogradContext()) {
                Variable lv = ctx.variable(logits, true);
                Variable yv = ctx.constant(targets);
                Variable loss = AutogradLosses.binaryCrossEntropyWithLogits(lv, yv);
                assertEquals((3.0f * (float) Math.log(2.0)) / 5.0f, loss.value().item(), 1.0e-5f, "stable extreme forward mean");
                loss.backward();
                float[] gradient = lv.grad().toFloatArray();
                assertEquals(0.1f, gradient[0], 1.0e-6f, "zero logit, target 0");
                assertEquals(-0.1f, gradient[1], 1.0e-6f, "zero logit, target 1");
                assertEquals(0.0f, gradient[2], 1.0e-6f, "zero logit, target 0.5");
                assertEquals(0.0f, gradient[3], 1.0e-6f, "negative extreme");
                assertEquals(0.0f, gradient[4], 1.0e-6f, "positive extreme");
            } finally {
                targets.release();
                logits.release();
            }
        }
    }

    @Test
    void binaryCrossEntropyValidatesTargetShapeAndRange() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor logits = TensorFactory.of(new float[]{ 0.5f, -0.5f, 1.0f, -1.0f }, backend, 2, 2);
            Tensor wrongShape = TensorFactory.of(new float[]{ 0.0f, 1.0f, 0.0f, 1.0f }, backend, 4);
            Tensor negative = TensorFactory.of(new float[]{ -0.1f, 0.5f, 0.5f, 1.0f }, backend, 2, 2);
            Tensor aboveOne = TensorFactory.of(new float[]{ 0.0f, 1.1f, 0.5f, 1.0f }, backend, 2, 2);
            Tensor nanTarget = TensorFactory.of(new float[]{ Float.NaN, 0.5f, 0.5f, 1.0f }, backend, 2, 2);
            try (AutogradContext ctx = new AutogradContext()) {
                Variable lv = ctx.variable(logits, true);
                assertThrows(IllegalArgumentException.class,
                        () -> AutogradLosses.binaryCrossEntropyWithLogits(lv, ctx.constant(wrongShape)));
                assertThrows(IllegalArgumentException.class,
                        () -> AutogradLosses.binaryCrossEntropyWithLogits(lv, ctx.constant(negative)));
                assertThrows(IllegalArgumentException.class,
                        () -> AutogradLosses.binaryCrossEntropyWithLogits(lv, ctx.constant(aboveOne)));
                assertThrows(IllegalArgumentException.class,
                        () -> AutogradLosses.binaryCrossEntropyWithLogits(lv, ctx.constant(nanTarget)));
            } finally {
                logits.release();
            }
        }
    }

    @Test
    void crossEntropyWithLogitsMatchesFiniteDifferencesAndHandlesLargeShifts() {
        CpuBackend backend = new CpuBackend();
        float[] logits = {
                100.2f, 99.5f, 100.8f, 99.1f,
                -50.1f, -49.2f, -50.6f, -49.8f
        }; // [2, 4] — tests log-softmax max-shift numerical stability
        int[] targetIndices = { 2, 1 };
        float[] dlogits = { 0.1f, -0.2f, 0.15f, -0.05f, -0.1f, 0.25f, -0.15f, 0.05f };
        float eps = 1.0e-2f;

        Tensor l = TensorFactory.of(logits, backend, 2, 4);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable lv = ctx.variable(l, true);
            Variable loss = AutogradLosses.crossEntropyWithLogits(lv, targetIndices);
            float expected = crossEntropy(logits, targetIndices, 2, 4);
            assertEquals(expected, loss.value().item(), 1.0e-4f, "CrossEntropy forward");
            loss.backward();
            float analytic = dot(lv.grad().toFloatArray(), dlogits);
            float upper = crossEntropy(perturb(logits, dlogits, eps), targetIndices, 2, 4);
            float lower = crossEntropy(perturb(logits, dlogits, -eps), targetIndices, 2, 4);
            assertEquals((upper - lower) / (2.0f * eps), analytic, 3.0e-3f, "CrossEntropy grad");
        } finally {
            l.release();
            backend.close();
        }
    }

    private static float crossEntropy(float[] logits, int[] targets, int rows, int cols) {
        double sum = 0.0;
        for (int r = 0; r < rows; r++) {
            int base = r * cols;
            float max = Float.NEGATIVE_INFINITY;
            for (int c = 0; c < cols; c++) {
                max = Math.max(max, logits[base + c]);
            }
            double expSum = 0.0;
            for (int c = 0; c < cols; c++) {
                expSum += Math.exp(logits[base + c] - max);
            }
            double logZ = Math.log(expSum);
            sum += -(logits[base + targets[r]] - max - logZ);
        }
        return (float) (sum / rows);
    }

    @Test
    void rmsNormAndLayerNormMatchFiniteDifferences() {
        CpuBackend backend = new CpuBackend();
        float[] x = { 0.5f, -1.0f, 1.5f, -0.2f, 0.8f, 0.3f }; // [2, 3]
        float[] w = { 1.2f, 0.7f, 0.9f };
        float[] b = { 0.1f, -0.2f, 0.3f };
        float[] dx = { 0.2f, -0.1f, 0.3f, -0.25f, 0.15f, 0.1f };
        float[] dw = { 0.1f, -0.2f, 0.15f };
        float[] db = { -0.1f, 0.2f, -0.05f };
        float normEps = 1.0e-5f;
        float fdEps = 1.0e-3f;

        Tensor xt = TensorFactory.of(x, backend, 2, 3);
        Tensor wt = TensorFactory.of(w, backend, 3);
        Tensor bt = TensorFactory.of(b, backend, 3);
        try {
            // RMSNorm
            try (AutogradContext ctx = new AutogradContext()) {
                Variable xv = ctx.variable(xt, true);
                Variable wv = ctx.variable(wt, true);
                new DifferentiableRMSNorm(wv, normEps).forward(xv).sum().backward();
                float analytic = dot(xv.grad().toFloatArray(), dx) + dot(wv.grad().toFloatArray(), dw);
                float upper = rmsNormSum(perturb(x, dx, fdEps), perturb(w, dw, fdEps), normEps);
                float lower = rmsNormSum(perturb(x, dx, -fdEps), perturb(w, dw, -fdEps), normEps);
                assertEquals((upper - lower) / (2.0f * fdEps), analytic, 5.0e-3f, "RMSNorm");
            }
            // LayerNorm (use fresh leaf tensors so gradients do not accumulate from RMSNorm)
            Tensor xt2 = TensorFactory.of(x, backend, 2, 3);
            Tensor wt2 = TensorFactory.of(w, backend, 3);
            try (AutogradContext ctx = new AutogradContext()) {
                Variable xv = ctx.variable(xt2, true);
                Variable wv = ctx.variable(wt2, true);
                Variable bv = ctx.variable(bt, true);
                new DifferentiableLayerNorm(wv, bv, normEps).forward(xv).sum().backward();
                float analytic = dot(xv.grad().toFloatArray(), dx)
                        + dot(wv.grad().toFloatArray(), dw)
                        + dot(bv.grad().toFloatArray(), db);
                float upper = layerNormSum(
                        perturb(x, dx, fdEps), perturb(w, dw, fdEps), perturb(b, db, fdEps), normEps);
                float lower = layerNormSum(
                        perturb(x, dx, -fdEps), perturb(w, dw, -fdEps), perturb(b, db, -fdEps), normEps);
                assertEquals((upper - lower) / (2.0f * fdEps), analytic, 5.0e-3f, "LayerNorm");
            } finally {
                wt2.release();
                xt2.release();
            }
        } finally {
            bt.release();
            wt.release();
            xt.release();
            backend.close();
        }
    }

    private static float mse(float[] p, float[] t) {
        double s = 0.0;
        for (int i = 0; i < p.length; i++) {
            double d = p[i] - t[i];
            s += d * d;
        }
        return (float) (s / p.length);
    }

    private static float mae(float[] p, float[] t) {
        double s = 0.0;
        for (int i = 0; i < p.length; i++) s += Math.abs(p[i] - t[i]);
        return (float) (s / p.length);
    }

    private static float bceWithLogits(float[] z, float[] y) {
        double s = 0.0;
        for (int i = 0; i < z.length; i++) {
            double val = Math.max(z[i], 0.0) - z[i] * y[i] + Math.log1p(Math.exp(-Math.abs(z[i])));
            s += val;
        }
        return (float) (s / z.length);
    }

    private static float rmsNormSum(float[] x, float[] w, float eps) {
        double total = 0.0;
        for (int r = 0; r < 2; r++) {
            double sq = 0.0;
            for (int c = 0; c < 3; c++) sq += (double) x[r * 3 + c] * x[r * 3 + c];
            double inv = 1.0 / Math.sqrt(sq / 3.0 + eps);
            for (int c = 0; c < 3; c++) total += x[r * 3 + c] * inv * w[c];
        }
        return (float) total;
    }

    private static float layerNormSum(float[] x, float[] w, float[] b, float eps) {
        double total = 0.0;
        for (int r = 0; r < 2; r++) {
            double mean = 0.0;
            for (int c = 0; c < 3; c++) mean += x[r * 3 + c];
            mean /= 3.0;
            double var = 0.0;
            for (int c = 0; c < 3; c++) {
                double d = x[r * 3 + c] - mean;
                var += d * d;
            }
            double inv = 1.0 / Math.sqrt(var / 3.0 + eps);
            for (int c = 0; c < 3; c++) total += (x[r * 3 + c] - mean) * inv * w[c] + b[c];
        }
        return (float) total;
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
