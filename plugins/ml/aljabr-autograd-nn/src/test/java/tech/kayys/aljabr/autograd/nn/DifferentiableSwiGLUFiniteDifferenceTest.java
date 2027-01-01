package tech.kayys.aljabr.autograd.nn;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Central finite-difference verification for {@link DifferentiableSwiGLU}. */
class DifferentiableSwiGLUFiniteDifferenceTest {

    @Test
    void directionalDerivativeMatchesCentralFiniteDifferenceForAllWeightsAndInput() {
        CpuBackend backend = new CpuBackend();
        // input: [2, 3], gate/up: [4, 3], down: [3, 4]
        float[] x = { 0.4f, -0.6f, 0.8f, -0.3f, 0.5f, 0.2f };
        float[] wg = { 0.3f, -0.2f, 0.4f, 0.5f, 0.1f, -0.3f, -0.4f, 0.2f, 0.6f, 0.2f, -0.5f, 0.3f };
        float[] wu = { -0.2f, 0.4f, 0.1f, 0.3f, -0.5f, 0.2f, 0.6f, 0.1f, -0.3f, -0.4f, 0.3f, 0.5f };
        float[] wd = { 0.2f, -0.3f, 0.4f, 0.1f, -0.5f, 0.3f, 0.2f, -0.1f, 0.4f, 0.2f, -0.3f, 0.5f };

        float[] dx = { 0.1f, -0.2f, 0.15f, -0.1f, 0.25f, -0.15f };
        float[] dwg = { 0.1f, 0.05f, -0.1f, 0.15f, -0.05f, 0.1f, -0.1f, 0.1f, 0.05f, 0.05f, -0.15f, 0.1f };
        float[] dwu = { -0.1f, 0.15f, 0.05f, -0.05f, 0.1f, -0.1f, 0.1f, -0.05f, 0.15f, 0.05f, 0.1f, -0.1f };
        float[] dwd = { 0.05f, -0.1f, 0.15f, -0.05f, 0.1f, 0.05f, -0.15f, 0.1f, 0.1f, -0.05f, 0.05f, -0.1f };

        float eps = 1.0e-3f;
        Tensor xt = TensorFactory.of(x, backend, 2, 3);
        Tensor wgt = TensorFactory.of(wg, backend, 4, 3);
        Tensor wut = TensorFactory.of(wu, backend, 4, 3);
        Tensor wdt = TensorFactory.of(wd, backend, 3, 4);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable xv = ctx.variable(xt, true);
            Variable wgv = ctx.variable(wgt, true);
            Variable wuv = ctx.variable(wut, true);
            Variable wdv = ctx.variable(wdt, true);
            new DifferentiableSwiGLU(wgv, wuv, wdv).forward(xv).sum().backward();

            float analytic = dot(xv.grad().toFloatArray(), dx)
                    + dot(wgv.grad().toFloatArray(), dwg)
                    + dot(wuv.grad().toFloatArray(), dwu)
                    + dot(wdv.grad().toFloatArray(), dwd);
            float upper = swigluSum(
                    perturb(x, dx, eps), perturb(wg, dwg, eps),
                    perturb(wu, dwu, eps), perturb(wd, dwd, eps));
            float lower = swigluSum(
                    perturb(x, dx, -eps), perturb(wg, dwg, -eps),
                    perturb(wu, dwu, -eps), perturb(wd, dwd, -eps));
            assertEquals((upper - lower) / (2.0f * eps), analytic, 8.0e-3f,
                    "SwiGLU directional derivative should match central differences");
        } finally {
            wdt.release();
            wut.release();
            wgt.release();
            xt.release();
            backend.close();
        }
    }

    private static float swigluSum(float[] x, float[] wg, float[] wu, float[] wd) {
        double[] hidden = new double[2 * 4];
        for (int r = 0; r < 2; r++) {
            for (int h = 0; h < 4; h++) {
                double g = 0.0;
                double u = 0.0;
                for (int k = 0; k < 3; k++) {
                    g += (double) x[r * 3 + k] * wg[h * 3 + k];
                    u += (double) x[r * 3 + k] * wu[h * 3 + k];
                }
                double silu = g / (1.0 + Math.exp(-g));
                hidden[r * 4 + h] = silu * u;
            }
        }
        double total = 0.0;
        for (int r = 0; r < 2; r++) {
            for (int o = 0; o < 3; o++) {
                double val = 0.0;
                for (int h = 0; h < 4; h++) {
                    val += hidden[r * 4 + h] * wd[o * 4 + h];
                }
                total += val;
            }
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
