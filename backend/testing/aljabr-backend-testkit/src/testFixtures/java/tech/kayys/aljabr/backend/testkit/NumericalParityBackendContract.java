package tech.kayys.aljabr.backend.testkit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Shared cross-backend numerical parity contract comparing backend operators
 * against independent double-precision scalar reference implementations.
 */
public final class NumericalParityBackendContract {

    private NumericalParityBackendContract() {
    }

    public static void assertCoreOperatorsMatchScalarDoubleReference(
            ComputeBackend backend,
            float matmulTolerance,
            float unaryTolerance,
            float normTolerance,
            float attentionTolerance) {
        assertMatmulParity(backend, matmulTolerance);
        assertSoftmaxStabilityAndParity(backend, normTolerance);
        assertSiluAndGeluParity(backend, unaryTolerance);
        assertRmsNormAndLayerNormParity(backend, normTolerance);
        assertAttentionParity(backend, attentionTolerance);
    }

    private static void assertMatmulParity(ComputeBackend backend, float tolerance) {
        // Non-square dimensions crossing common SIMD/tile boundaries.
        int m = 19, k = 37, n = 23;
        Random random = new Random(20261229L);
        float[] aData = randomArray(random, m * k, -1.5f, 1.5f);
        float[] bData = randomArray(random, k * n, -1.5f, 1.5f);

        double[] expected = new double[m * n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int p = 0; p < k; p++) {
                    sum += (double) aData[i * k + p] * bData[p * n + j];
                }
                expected[i * n + j] = sum;
            }
        }

        try (Tensor a = TensorFactory.of(aData, backend, m, k);
             Tensor b = TensorFactory.of(bData, backend, k, n);
             Tensor actual = backend.matmul(a, b)) {
            assertClose("matmul", expected, actual.toFloatArray(), tolerance);
        }
    }

    private static void assertSoftmaxStabilityAndParity(ComputeBackend backend, float tolerance) {
        int rows = 4, cols = 17;
        Random random = new Random(90125L);
        float[] inputData = randomArray(random, rows * cols, -50.0f, 50.0f);
        // Inject large offset on row 0 to stress max-subtraction stability.
        for (int c = 0; c < cols; c++) {
            inputData[c] += 1000.0f;
        }

        double[] expected = new double[rows * cols];
        for (int r = 0; r < rows; r++) {
            double max = Double.NEGATIVE_INFINITY;
            for (int c = 0; c < cols; c++) {
                max = Math.max(max, inputData[r * cols + c]);
            }
            double sum = 0.0;
            for (int c = 0; c < cols; c++) {
                double e = Math.exp(inputData[r * cols + c] - max);
                expected[r * cols + c] = e;
                sum += e;
            }
            for (int c = 0; c < cols; c++) {
                expected[r * cols + c] /= sum;
            }
        }

        try (Tensor input = TensorFactory.of(inputData, backend, rows, cols);
             Tensor actual = backend.softmax(input, -1)) {
            float[] actualData = actual.toFloatArray();
            assertClose("softmax", expected, actualData, tolerance);
            for (int r = 0; r < rows; r++) {
                double rowSum = 0.0;
                for (int c = 0; c < cols; c++) {
                    rowSum += actualData[r * cols + c];
                }
                assertEquals(1.0, rowSum, tolerance * cols, "softmax row sum at row " + r);
            }
        }
    }

    private static void assertSiluAndGeluParity(ComputeBackend backend, float tolerance) {
        int length = 33;
        Random random = new Random(424242L);
        float[] inputData = randomArray(random, length, -6.0f, 6.0f);

        double[] expectedSilu = new double[length];
        double[] expectedGelu = new double[length];
        double sqrtTwoOverPi = Math.sqrt(2.0 / Math.PI);
        for (int i = 0; i < length; i++) {
            double x = inputData[i];
            expectedSilu[i] = x / (1.0 + Math.exp(-x));
            double inner = sqrtTwoOverPi * (x + 0.044715 * x * x * x);
            expectedGelu[i] = 0.5 * x * (1.0 + Math.tanh(inner));
        }

        try (Tensor input = TensorFactory.of(inputData, backend, length);
             Tensor silu = backend.silu(input);
             Tensor gelu = backend.gelu(input)) {
            assertClose("silu", expectedSilu, silu.toFloatArray(), tolerance);
            assertClose("gelu", expectedGelu, gelu.toFloatArray(), tolerance);
        }
    }

    private static void assertRmsNormAndLayerNormParity(ComputeBackend backend, float tolerance) {
        int rows = 3, dim = 21;
        float eps = 1.0e-5f;
        Random random = new Random(777888L);
        float[] xData = randomArray(random, rows * dim, -2.0f, 2.0f);
        float[] wData = randomArray(random, dim, 0.5f, 1.5f);
        float[] bData = randomArray(random, dim, -0.5f, 0.5f);

        double[] expectedRms = new double[rows * dim];
        double[] expectedLayer = new double[rows * dim];
        for (int r = 0; r < rows; r++) {
            double mean = 0.0;
            double sqSum = 0.0;
            for (int d = 0; d < dim; d++) {
                double v = xData[r * dim + d];
                mean += v;
                sqSum += v * v;
            }
            mean /= dim;
            double rmsInv = 1.0 / Math.sqrt(sqSum / dim + eps);
            double var = 0.0;
            for (int d = 0; d < dim; d++) {
                double diff = xData[r * dim + d] - mean;
                var += diff * diff;
            }
            double stdInv = 1.0 / Math.sqrt(var / dim + eps);
            for (int d = 0; d < dim; d++) {
                double v = xData[r * dim + d];
                expectedRms[r * dim + d] = v * rmsInv * wData[d];
                expectedLayer[r * dim + d] = ((v - mean) * stdInv) * wData[d] + bData[d];
            }
        }

        try (Tensor x = TensorFactory.of(xData, backend, rows, dim);
             Tensor w = TensorFactory.of(wData, backend, dim);
             Tensor b = TensorFactory.of(bData, backend, dim);
             Tensor rms = backend.rmsNorm(x, w, eps);
             Tensor layer = backend.layerNorm(x, new long[] {dim}, w, b, eps)) {
            assertClose("rmsNorm", expectedRms, rms.toFloatArray(), tolerance);
            assertClose("layerNorm", expectedLayer, layer.toFloatArray(), tolerance);
        }
    }

    private static void assertAttentionParity(ComputeBackend backend, float tolerance) {
        int batch = 1, heads = 2, seq = 5, headDim = 13;
        Random random = new Random(13579L);
        float[] qData = randomArray(random, batch * heads * seq * headDim, -1.0f, 1.0f);
        float[] kData = randomArray(random, batch * heads * seq * headDim, -1.0f, 1.0f);
        float[] vData = randomArray(random, batch * heads * seq * headDim, -1.0f, 1.0f);

        for (boolean causal : new boolean[] {false, true}) {
            double[] expected = referenceAttention(qData, kData, vData, heads, seq, headDim, causal);
            try (Tensor q = TensorFactory.of(qData, backend, batch, heads, seq, headDim);
                 Tensor k = TensorFactory.of(kData, backend, batch, heads, seq, headDim);
                 Tensor v = TensorFactory.of(vData, backend, batch, heads, seq, headDim);
                 Tensor actual = backend.attention(q, k, v, null, causal)) {
                assertClose("attention(causal=" + causal + ")", expected, actual.toFloatArray(), tolerance);
            }
        }
    }

    private static double[] referenceAttention(
            float[] q, float[] k, float[] v, int heads, int seq, int headDim, boolean causal) {
        double[] out = new double[heads * seq * headDim];
        double scale = 1.0 / Math.sqrt(headDim);
        for (int h = 0; h < heads; h++) {
            int headBase = h * seq * headDim;
            for (int qi = 0; qi < seq; qi++) {
                int keyLimit = causal ? qi + 1 : seq;
                double[] scores = new double[keyLimit];
                double max = Double.NEGATIVE_INFINITY;
                for (int ki = 0; ki < keyLimit; ki++) {
                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++) {
                        dot += (double) q[headBase + qi * headDim + d]
                                * k[headBase + ki * headDim + d];
                    }
                    scores[ki] = dot * scale;
                    max = Math.max(max, scores[ki]);
                }
                double denom = 0.0;
                for (int ki = 0; ki < keyLimit; ki++) {
                    scores[ki] = Math.exp(scores[ki] - max);
                    denom += scores[ki];
                }
                for (int d = 0; d < headDim; d++) {
                    double acc = 0.0;
                    for (int ki = 0; ki < keyLimit; ki++) {
                        acc += (scores[ki] / denom) * v[headBase + ki * headDim + d];
                    }
                    out[headBase + qi * headDim + d] = acc;
                }
            }
        }
        return out;
    }

    private static float[] randomArray(Random random, int length, float min, float max) {
        float[] data = new float[length];
        float span = max - min;
        for (int i = 0; i < length; i++) {
            data[i] = min + random.nextFloat() * span;
        }
        return data;
    }

    private static void assertClose(String op, double[] expected, float[] actual, float tolerance) {
        assertEquals(expected.length, actual.length, op + " length mismatch");
        for (int i = 0; i < expected.length; i++) {
            int index = i;
            double expectedValue = expected[i];
            float value = actual[i];
            assertTrue(Float.isFinite(value), op + " produced non-finite value at index " + index);
            double diff = Math.abs(expectedValue - value);
            double allowed = Math.max(tolerance, tolerance * Math.max(Math.abs(expectedValue), Math.abs(value)));
            assertTrue(diff <= allowed,
                    () -> op + " mismatch at index " + index + ": expected=" + expectedValue
                            + ", actual=" + value + ", diff=" + diff + ", allowed=" + allowed);
        }
    }
}
