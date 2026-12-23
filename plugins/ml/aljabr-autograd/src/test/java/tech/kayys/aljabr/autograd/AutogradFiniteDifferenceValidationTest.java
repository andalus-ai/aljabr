package tech.kayys.aljabr.autograd;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/** Independent central-difference checks for eager reverse-mode gradients. */
class AutogradFiniteDifferenceValidationTest {

    @Test
    void directionalDerivativeMatchesCentralFiniteDifferenceForBothOperands() {
        CpuBackend backend = new CpuBackend();
        float[] xValues = { 0.7f, -1.2f, 2.1f };
        float[] yValues = { 1.3f, 0.8f, -0.9f };
        float[] dx = { 0.25f, -0.6f, 0.4f };
        float[] dy = { -0.5f, 0.2f, 0.75f };
        Tensor x = TensorFactory.of(xValues, backend, 3);
        Tensor y = TensorFactory.of(yValues, backend, 3);

        try (AutogradContext context = new AutogradContext()) {
            Variable xv = context.variable(x);
            Variable yv = context.variable(y);
            xv.mul(yv).add(xv.div(yv)).sum().backward();

            float analytic = dot(xv.grad().toFloatArray(), dx)
                    + dot(yv.grad().toFloatArray(), dy);
            float epsilon = 1.0e-3f;
            float upper = evaluate(backend, perturb(xValues, dx, epsilon),
                    perturb(yValues, dy, epsilon));
            float lower = evaluate(backend, perturb(xValues, dx, -epsilon),
                    perturb(yValues, dy, -epsilon));
            float numerical = (upper - lower) / (2.0f * epsilon);

            assertEquals(numerical, analytic, 3.0e-3f,
                    "reverse-mode directional derivative should match central differences");
        } finally {
            x.release();
            y.release();
            backend.close();
        }
    }

    @Test
    void directionalDerivativeRemainsAccurateAcrossDeterministicInputs() {
        CpuBackend backend = new CpuBackend();
        float[][] xs = {
                { 0.4f, 1.1f, -0.8f },
                { -1.5f, 0.6f, 2.0f },
                { 2.2f, -0.35f, 0.9f }
        };
        float[][] ys = {
                { 1.2f, -0.7f, 0.95f },
                { 0.8f, 1.7f, -1.1f },
                { -1.3f, 0.75f, 1.4f }
        };
        float[] dx = { 0.3f, -0.2f, 0.5f };
        float[] dy = { -0.4f, 0.6f, 0.1f };
        float epsilon = 1.0e-3f;

        try {
            for (int trial = 0; trial < xs.length; trial++) {
                Tensor x = TensorFactory.of(xs[trial], backend, 3);
                Tensor y = TensorFactory.of(ys[trial], backend, 3);
                try (AutogradContext context = new AutogradContext()) {
                    Variable xv = context.variable(x);
                    Variable yv = context.variable(y);
                    xv.mul(yv).add(xv.div(yv)).sum().backward();

                    float analytic = dot(xv.grad().toFloatArray(), dx)
                            + dot(yv.grad().toFloatArray(), dy);
                    float upper = evaluate(backend, perturb(xs[trial], dx, epsilon),
                            perturb(ys[trial], dy, epsilon));
                    float lower = evaluate(backend, perturb(xs[trial], dx, -epsilon),
                            perturb(ys[trial], dy, -epsilon));
                    float numerical = (upper - lower) / (2.0f * epsilon);

                    assertEquals(numerical, analytic, 4.0e-3f,
                            "directional derivative mismatch for deterministic trial " + trial);
                } finally {
                    x.release();
                    y.release();
                }
            }
        } finally {
            backend.close();
        }
    }

    private static float evaluate(CpuBackend backend, float[] xValues, float[] yValues) {
        Tensor x = TensorFactory.of(xValues, backend, xValues.length);
        Tensor y = TensorFactory.of(yValues, backend, yValues.length);
        try (AutogradContext context = new AutogradContext()) {
            Variable xv = context.variable(x);
            Variable yv = context.variable(y);
            return xv.mul(yv).add(xv.div(yv)).sum().value().item();
        } finally {
            x.release();
            y.release();
        }
    }

    private static float[] perturb(float[] values, float[] direction, float scale) {
        float[] result = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = values[i] + scale * direction[i];
        }
        return result;
    }

    private static float dot(float[] left, float[] right) {
        float result = 0.0f;
        for (int i = 0; i < left.length; i++) {
            result += left[i] * right[i];
        }
        return result;
    }
}
