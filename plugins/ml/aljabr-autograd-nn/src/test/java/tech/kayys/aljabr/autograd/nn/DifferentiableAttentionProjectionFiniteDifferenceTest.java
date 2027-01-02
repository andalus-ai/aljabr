package tech.kayys.aljabr.autograd.nn;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Independent directional finite-difference checks for every MHA projection matrix. */
class DifferentiableAttentionProjectionFiniteDifferenceTest {

    private static final int EMBED = 4;
    private static final int SEQ = 3;
    private static final float EPSILON = 1.0e-3f;
    private static final float TOLERANCE = 8.0e-3f;

    @Test
    void everyProjectionMatrixMatchesIndependentFiniteDifferences() {
        float[] q = {
                0.2f, -0.3f, 0.5f, 0.1f,
                -0.4f, 0.6f, 0.2f, -0.1f,
                0.3f, 0.2f, -0.5f, 0.4f
        };
        float[] k = {
                -0.1f, 0.4f, 0.3f, -0.2f,
                0.5f, -0.2f, 0.1f, 0.6f,
                -0.3f, 0.2f, 0.4f, 0.1f
        };
        float[] v = {
                0.6f, 0.1f, -0.2f, 0.3f,
                -0.2f, 0.5f, 0.4f, -0.1f,
                0.1f, -0.4f, 0.2f, 0.5f
        };
        float[] wq = weights(0.11f);
        float[] wk = weights(-0.07f);
        float[] wv = weights(0.05f);
        float[] wo = weights(-0.03f);
        float[] dwq = direction(0.13f);
        float[] dwk = direction(-0.09f);
        float[] dwv = direction(0.17f);
        float[] dwo = direction(-0.12f);

        try (CpuBackend backend = new CpuBackend();
             AutogradContext context = new AutogradContext()) {
            Tensor qt = TensorFactory.of(q, backend, 1, SEQ, EMBED);
            Tensor kt = TensorFactory.of(k, backend, 1, SEQ, EMBED);
            Tensor vt = TensorFactory.of(v, backend, 1, SEQ, EMBED);
            Tensor wqt = TensorFactory.of(wq, backend, EMBED, EMBED);
            Tensor wkt = TensorFactory.of(wk, backend, EMBED, EMBED);
            Tensor wvt = TensorFactory.of(wv, backend, EMBED, EMBED);
            Tensor wot = TensorFactory.of(wo, backend, EMBED, EMBED);
            try {
                Variable qv = context.variable(qt, false);
                Variable kv = context.variable(kt, false);
                Variable vv = context.variable(vt, false);
                Variable wqv = context.variable(wqt, true);
                Variable wkv = context.variable(wkt, true);
                Variable wvv = context.variable(wvt, true);
                Variable wov = context.variable(wot, true);

                Variable output = DifferentiableAttention.multiHeadAttention(
                        qv, kv, vv, wqv, wkv, wvv, wov, 2, null, false);
                output.mul(output).sum().backward();

                assertDirectionalDerivative(backend, q, k, v, wq, wk, wv, wo,
                        dwq, dot(wqv.grad().toFloatArray(), dwq), 0,
                        "Wq projection");
                assertDirectionalDerivative(backend, q, k, v, wq, wk, wv, wo,
                        dwk, dot(wkv.grad().toFloatArray(), dwk), 1,
                        "Wk projection");
                assertDirectionalDerivative(backend, q, k, v, wq, wk, wv, wo,
                        dwv, dot(wvv.grad().toFloatArray(), dwv), 2,
                        "Wv projection");
                assertDirectionalDerivative(backend, q, k, v, wq, wk, wv, wo,
                        dwo, dot(wov.grad().toFloatArray(), dwo), 3,
                        "Wo projection");

                for (float g : wqv.grad().toFloatArray()) assertTrue(Float.isFinite(g));
                for (float g : wkv.grad().toFloatArray()) assertTrue(Float.isFinite(g));
                for (float g : wvv.grad().toFloatArray()) assertTrue(Float.isFinite(g));
                for (float g : wov.grad().toFloatArray()) assertTrue(Float.isFinite(g));
            } finally {
                wot.release();
                wvt.release();
                wkt.release();
                wqt.release();
                vt.release();
                kt.release();
                qt.release();
            }
        }
    }

    private static void assertDirectionalDerivative(
            CpuBackend backend, float[] q, float[] k, float[] v,
            float[] wq, float[] wk, float[] wv, float[] wo,
            float[] direction, float analytic, int projection, String label) {
        float[] plusWq = projection == 0 ? perturb(wq, direction, EPSILON) : wq;
        float[] plusWk = projection == 1 ? perturb(wk, direction, EPSILON) : wk;
        float[] plusWv = projection == 2 ? perturb(wv, direction, EPSILON) : wv;
        float[] plusWo = projection == 3 ? perturb(wo, direction, EPSILON) : wo;
        float[] minusWq = projection == 0 ? perturb(wq, direction, -EPSILON) : wq;
        float[] minusWk = projection == 1 ? perturb(wk, direction, -EPSILON) : wk;
        float[] minusWv = projection == 2 ? perturb(wv, direction, -EPSILON) : wv;
        float[] minusWo = projection == 3 ? perturb(wo, direction, -EPSILON) : wo;

        float upper = loss(backend, q, k, v, plusWq, plusWk, plusWv, plusWo);
        float lower = loss(backend, q, k, v, minusWq, minusWk, minusWv, minusWo);
        float numerical = (upper - lower) / (2.0f * EPSILON);
        assertEquals(numerical, analytic, TOLERANCE,
                label + " directional derivative mismatch");
    }

    private static float loss(
            CpuBackend backend, float[] q, float[] k, float[] v,
            float[] wq, float[] wk, float[] wv, float[] wo) {
        Tensor qt = TensorFactory.of(q, backend, 1, SEQ, EMBED);
        Tensor kt = TensorFactory.of(k, backend, 1, SEQ, EMBED);
        Tensor vt = TensorFactory.of(v, backend, 1, SEQ, EMBED);
        Tensor wqt = TensorFactory.of(wq, backend, EMBED, EMBED);
        Tensor wkt = TensorFactory.of(wk, backend, EMBED, EMBED);
        Tensor wvt = TensorFactory.of(wv, backend, EMBED, EMBED);
        Tensor wot = TensorFactory.of(wo, backend, EMBED, EMBED);
        try (AutogradContext context = new AutogradContext()) {
            Variable output = DifferentiableAttention.multiHeadAttention(
                    context.variable(qt, false),
                    context.variable(kt, false),
                    context.variable(vt, false),
                    context.variable(wqt, false),
                    context.variable(wkt, false),
                    context.variable(wvt, false),
                    context.variable(wot, false),
                    2, null, false);
            return output.mul(output).sum().value().toFloatArray()[0];
        } finally {
            wot.release();
            wvt.release();
            wkt.release();
            wqt.release();
            vt.release();
            kt.release();
            qt.release();
        }
    }

    private static float[] weights(float offset) {
        float[] values = new float[EMBED * EMBED];
        for (int i = 0; i < values.length; i++) {
            values[i] = offset + ((i * 7) % 11 - 5) * 0.025f;
        }
        return values;
    }

    private static float[] direction(float scale) {
        float[] values = new float[EMBED * EMBED];
        for (int i = 0; i < values.length; i++) {
            values[i] = scale * (((i * 5) % 9 - 4) * 0.1f);
        }
        return values;
    }

    private static float[] perturb(float[] values, float[] direction, float amount) {
        float[] result = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = values[i] + amount * direction[i];
        }
        return result;
    }

    private static float dot(float[] left, float[] right) {
        float result = 0.0f;
        for (int i = 0; i < left.length; i++) result += left[i] * right[i];
        return result;
    }
}
