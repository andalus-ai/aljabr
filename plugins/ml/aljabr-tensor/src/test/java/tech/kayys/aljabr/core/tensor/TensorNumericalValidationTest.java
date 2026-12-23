package tech.kayys.aljabr.core.tensor;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Random;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.backend.ComputeBackend;

/**
 * Numerical property checks for the CPU tensor path.
 *
 * <p>Expected values are computed with ordinary scalar Java loops rather than
 * by calling another Aljabr tensor operation.</p>
 */
class TensorNumericalValidationTest {

    private final ComputeBackend backend = new CpuBackend();

    @Test
    void broadcastElementwiseOperationsMatchIndependentScalarReference() {
        float[] matrixValues = { 1.0f, -2.0f, 3.5f, 4.0f, 0.25f, -6.0f };
        float[] rowValues = { 0.5f, -4.0f, 2.0f };
        Tensor matrix = TensorFactory.of(matrixValues, backend, 2, 3);
        Tensor row = TensorFactory.of(rowValues, backend, 1, 3);
        try {
            Tensor sum = backend.add(matrix, row);
            Tensor product = backend.mul(matrix, row);
            try {
                float[] expectedSum = new float[matrixValues.length];
                float[] expectedProduct = new float[matrixValues.length];
                for (int i = 0; i < matrixValues.length; i++) {
                    float broadcast = rowValues[i % rowValues.length];
                    expectedSum[i] = matrixValues[i] + broadcast;
                    expectedProduct[i] = matrixValues[i] * broadcast;
                }
                assertThat(sum.shape().dims()).containsExactly(2, 3);
                assertThat(sum.toFloatArray()).containsExactly(expectedSum);
                assertThat(product.toFloatArray()).containsExactly(expectedProduct);
            } finally {
                sum.release();
                product.release();
            }
        } finally {
            matrix.release();
            row.release();
        }
    }

    @Test
    void cpuMatrixMultiplicationMatchesSeededScalarDotProducts() {
        long seed = 0x54454E534F52L;
        Random random = new Random(seed);
        for (int trial = 0; trial < 50; trial++) {
            int rows = 1 + random.nextInt(6);
            int inner = 1 + random.nextInt(6);
            int columns = 1 + random.nextInt(6);
            float[] leftValues = randomValues(random, rows * inner);
            float[] rightValues = randomValues(random, inner * columns);
            float[] expected = scalarMultiply(leftValues, rightValues, rows, inner, columns);

            Tensor left = TensorFactory.of(leftValues, backend, rows, inner);
            Tensor right = TensorFactory.of(rightValues, backend, inner, columns);
            try {
                Tensor actual = backend.matmul(left, right);
                try {
                    assertThat(actual.shape().dims()).containsExactly(rows, columns);
                    float[] actualValues = actual.toFloatArray();
                    assertThat(actualValues).hasSize(expected.length);
                    for (int i = 0; i < expected.length; i++) {
                        assertThat(actualValues[i])
                                .as("seed=%d trial=%d shape=%dx%dx%d element=%d",
                                        seed, trial, rows, inner, columns, i)
                                .isCloseTo(expected[i],
                                        org.assertj.core.data.Offset.offset(2.0e-5f));
                    }
                } finally {
                    actual.release();
                }
            } finally {
                left.release();
                right.release();
            }
        }
    }

    private static float[] randomValues(Random random, int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = (random.nextFloat() * 2.0f) - 1.0f;
        }
        return values;
    }

    private static float[] scalarMultiply(
            float[] left, float[] right, int rows, int inner, int columns) {
        float[] result = new float[rows * columns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                float sum = 0.0f;
                for (int k = 0; k < inner; k++) {
                    sum += left[row * inner + k] * right[k * columns + column];
                }
                result[row * columns + column] = sum;
            }
        }
        return result;
    }
}
