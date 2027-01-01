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

    @Test
    void directionalDerivativeMatchesForMatmulTransposeMeanSubAndScalars() {
        CpuBackend backend = new CpuBackend();
        float[] aValues = { 0.4f, -0.7f, 1.1f, 0.2f, -0.5f, 0.8f }; // [2, 3]
        float[] bValues = { -0.6f, 0.9f, 0.3f, 0.5f, -0.4f, 0.7f }; // [2, 3] (used transposed as [3, 2])
        float[] biasValues = { 0.2f, -0.35f }; // [2]
        float[] da = { 0.2f, -0.15f, 0.3f, -0.25f, 0.1f, 0.35f };
        float[] db = { -0.3f, 0.25f, -0.1f, 0.2f, 0.4f, -0.2f };
        float[] dbias = { 0.15f, -0.4f };
        float epsilon = 1.0e-3f;

        Tensor a = TensorFactory.of(aValues, backend, 2, 3);
        Tensor b = TensorFactory.of(bValues, backend, 2, 3);
        Tensor bias = TensorFactory.of(biasValues, backend, 2);
        try (AutogradContext context = new AutogradContext()) {
            Variable av = context.variable(a);
            Variable bv = context.variable(b);
            Variable biasv = context.variable(bias);
            // Exercises matmul, transpose, addBias, scalar add/mul/div, sub, fan-out, and mean.
            Variable proj = av.matmul(bv.transpose(0, 1)).addBias(biasv);
            Variable scaled = proj.mul(1.5f).add(-0.25f).div(2.0f);
            scaled.mul(proj).sub(proj).mean().backward();

            float analytic = dot(av.grad().toFloatArray(), da)
                    + dot(bv.grad().toFloatArray(), db)
                    + dot(biasv.grad().toFloatArray(), dbias);
            float upper = evaluateComposite(
                    perturb(aValues, da, epsilon),
                    perturb(bValues, db, epsilon),
                    perturb(biasValues, dbias, epsilon));
            float lower = evaluateComposite(
                    perturb(aValues, da, -epsilon),
                    perturb(bValues, db, -epsilon),
                    perturb(biasValues, dbias, -epsilon));
            float numerical = (upper - lower) / (2.0f * epsilon);

            assertEquals(numerical, analytic, 5.0e-3f,
                    "composite reverse-mode directional derivative should match central differences");
        } finally {
            bias.release();
            b.release();
            a.release();
            backend.close();
        }
    }

    @Test
    void directionalDerivativeMatchesForActivationsAndElementwiseMath() {
        CpuBackend backend = new CpuBackend();
        // Keep values away from 0/kinks for finite-difference differentiability.
        float[] xValues = { 0.8f, 1.3f, 0.55f, 1.1f };
        float[] dx = { 0.2f, -0.3f, 0.4f, -0.15f };
        float epsilon = 1.0e-3f;

        assertUnaryMatchesFiniteDiff(backend, "relu", xValues, dx, epsilon,
                Variable::relu, x -> Math.max(0.0, x));
        assertUnaryMatchesFiniteDiff(backend, "silu", xValues, dx, epsilon,
                Variable::silu, x -> x / (1.0 + Math.exp(-x)));
        assertUnaryMatchesFiniteDiff(backend, "sigmoid", xValues, dx, epsilon,
                Variable::sigmoid, x -> 1.0 / (1.0 + Math.exp(-x)));
        assertUnaryMatchesFiniteDiff(backend, "tanh", xValues, dx, epsilon,
                Variable::tanh, Math::tanh);
        assertUnaryMatchesFiniteDiff(backend, "exp", xValues, dx, epsilon,
                Variable::exp, Math::exp);
        assertUnaryMatchesFiniteDiff(backend, "log", xValues, dx, epsilon,
                Variable::log, Math::log);
        assertUnaryMatchesFiniteDiff(backend, "sqrt", xValues, dx, epsilon,
                Variable::sqrt, Math::sqrt);
        assertUnaryMatchesFiniteDiff(backend, "abs", new float[]{ -0.8f, 1.3f, -0.55f, 1.1f },
                dx, epsilon, Variable::abs, Math::abs);
        assertUnaryMatchesFiniteDiff(backend, "pow", xValues, dx, epsilon,
                v -> v.pow(2.5f), x -> Math.pow(x, 2.5));
        backend.close();
    }

    private static void assertUnaryMatchesFiniteDiff(
            CpuBackend backend,
            String name,
            float[] xValues,
            float[] dx,
            float epsilon,
            java.util.function.Function<Variable, Variable> op,
            java.util.function.DoubleUnaryOperator ref) {
        Tensor x = TensorFactory.of(xValues, backend, xValues.length);
        try (AutogradContext context = new AutogradContext()) {
            Variable xv = context.variable(x);
            op.apply(xv).sum().backward();
            float analytic = dot(xv.grad().toFloatArray(), dx);

            double upper = 0.0;
            double lower = 0.0;
            for (int i = 0; i < xValues.length; i++) {
                upper += ref.applyAsDouble(xValues[i] + epsilon * dx[i]);
                lower += ref.applyAsDouble(xValues[i] - epsilon * dx[i]);
            }
            float numerical = (float) ((upper - lower) / (2.0 * epsilon));
            assertEquals(numerical, analytic, 5.0e-3f,
                    "unary directional derivative mismatch for " + name);
        } finally {
            x.release();
        }
    }

    private static float evaluateComposite(float[] a, float[] b, float[] bias) {
        double sum = 0.0;
        for (int row = 0; row < 2; row++) {
            for (int col = 0; col < 2; col++) {
                double proj = bias[col];
                for (int k = 0; k < 3; k++) {
                    proj += (double) a[row * 3 + k] * b[col * 3 + k];
                }
                double scaled = (proj * 1.5 - 0.25) / 2.0;
                sum += scaled * proj - proj;
            }
        }
        return (float) (sum / 4.0);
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
