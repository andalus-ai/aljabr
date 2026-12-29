package tech.kayys.aljabr.autograd.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Independent central-difference directional-derivative verification for
 * {@link DifferentiableLinear} parameters and inputs under nonlinear loss.
 */
class DifferentiableLinearFiniteDifferenceTest {

    @Test
    void directionalDerivativeMatchesCentralFiniteDifferenceForInputWeightAndBias() {
        try (CpuBackend backend = new CpuBackend()) {
            float[] xValues = {0.4f, -0.9f, 1.2f, -0.3f, 0.8f, 0.5f};
            float[] wValues = {0.7f, -0.2f, 0.5f, -0.6f, 0.3f, 0.9f};
            float[] bValues = {-0.25f, 0.65f};

            float[] dx = {0.15f, -0.30f, 0.20f, 0.10f, -0.25f, 0.35f};
            float[] dw = {-0.20f, 0.40f, -0.15f, 0.25f, -0.30f, 0.10f};
            float[] db = {0.35f, -0.45f};

            Tensor xTensor = TensorFactory.of(xValues, backend, 2, 3);
            Tensor wTensor = TensorFactory.of(wValues, backend, 2, 3);
            Tensor bTensor = TensorFactory.of(bValues, backend, 2);

            try (Linear layer = new Linear(wTensor, bTensor);
                 AutogradContext context = new AutogradContext()) {
                Variable x = context.variable(xTensor);
                DifferentiableLinear differentiable = new DifferentiableLinear(layer, context);
                Variable y = differentiable.forward(x);
                // Nonlinear scalar loss: 0.5 * sum(y^2)
                y.mul(y).sum().backward();

                float analytic = dot(x.grad().toFloatArray(), dx)
                        + dot(differentiable.weightGradient().toFloatArray(), dw)
                        + dot(differentiable.biasGradient().toFloatArray(), db);

                float epsilon = 1.0e-3f;
                float upper = evaluateLoss(backend,
                        perturb(xValues, dx, epsilon),
                        perturb(wValues, dw, epsilon),
                        perturb(bValues, db, epsilon));
                float lower = evaluateLoss(backend,
                        perturb(xValues, dx, -epsilon),
                        perturb(wValues, dw, -epsilon),
                        perturb(bValues, db, -epsilon));
                float numerical = (upper - lower) / (2.0f * epsilon);

                assertEquals(numerical, analytic, 5.0e-3f,
                        "DifferentiableLinear directional derivative must match central differences");
            } finally {
                xTensor.release();
            }
        }
    }

    private static float evaluateLoss(CpuBackend backend, float[] x, float[] w, float[] b) {
        double sum = 0.0;
        for (int row = 0; row < 2; row++) {
            for (int out = 0; out < 2; out++) {
                double y = b[out];
                for (int col = 0; col < 3; col++) {
                    y += (double) x[row * 3 + col] * w[out * 3 + col];
                }
                sum += y * y;
            }
        }
        return (float) sum;
    }

    private static float[] perturb(float[] base, float[] direction, float step) {
        float[] result = new float[base.length];
        for (int i = 0; i < base.length; i++) {
            result[i] = base[i] + step * direction[i];
        }
        return result;
    }

    private static float dot(float[] a, float[] b) {
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += (double) a[i] * b[i];
        }
        return (float) sum;
    }
}
