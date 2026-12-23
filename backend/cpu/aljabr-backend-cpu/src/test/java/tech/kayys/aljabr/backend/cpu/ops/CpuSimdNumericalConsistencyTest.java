package tech.kayys.aljabr.backend.cpu.ops;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Random;

import org.junit.jupiter.api.Test;

/**
 * Checks the Vector API CPU kernels against independent scalar calculations.
 *
 * <p>The oracle deliberately uses ordinary Java arrays and scalar arithmetic;
 * it does not call CpuOps or MatmulCpu.</p>
 */
class CpuSimdNumericalConsistencyTest {

    private static final float ABSOLUTE_TOLERANCE = 2.0e-6f;
    private static final float RELATIVE_TOLERANCE = 2.0e-6f;

    @Test
    void pointwiseKernelsMatchScalarOracleAcrossVectorAndTailBoundaries() {
        int lanes = CpuOps.SPECIES.length();
        int[] lengths = {1, Math.max(1, lanes - 1), lanes, lanes + 1, 2 * lanes + 3};
        Random random = new Random(0x51_4D_44L);

        for (int length : lengths) {
            float[] left = new float[length];
            float[] right = new float[length];
            for (int i = 0; i < length; i++) {
                left[i] = (random.nextFloat() - 0.5f) * 32.0f;
                right[i] = 0.25f + random.nextFloat() * 8.0f;
            }

            try (Arena arena = Arena.ofConfined()) {
                MemorySegment a = arena.allocate((long) length * Float.BYTES);
                MemorySegment b = arena.allocate((long) length * Float.BYTES);
                MemorySegment output = arena.allocate((long) length * Float.BYTES);
                write(a, left);
                write(b, right);

                assertPointwise(length, left, right, output, (x, y, dst, n) -> CpuOps.add(x, y, dst, n),
                        (x, y) -> x + y, "add");
                assertPointwise(length, left, right, output, (x, y, dst, n) -> CpuOps.sub(x, y, dst, n),
                        (x, y) -> x - y, "subtract");
                assertPointwise(length, left, right, output, (x, y, dst, n) -> CpuOps.mul(x, y, dst, n),
                        (x, y) -> x * y, "multiply");
                assertPointwise(length, left, right, output, (x, y, dst, n) -> CpuOps.div(x, y, dst, n),
                        (x, y) -> x / y, "divide");
            }
        }
    }

    @Test
    void blockedSimdMatrixMultiplicationMatchesIndependentScalarReference() {
        int lanes = CpuOps.SPECIES.length();
        int[][] shapes = {
                {3, lanes + 3, 5},
                {33, 17, 35}
        };
        Random random = new Random(0x4D_41_54_4D_55_4CL);

        for (int[] shape : shapes) {
            int m = shape[0];
            int n = shape[1];
            int k = shape[2];
            float[] left = randomMatrix(random, m * k);
            float[] right = randomMatrix(random, k * n);
            float[] expected = scalarMatmul(left, right, m, n, k);

            try (Arena arena = Arena.ofConfined()) {
                MemorySegment a = arena.allocate((long) left.length * Float.BYTES);
                MemorySegment b = arena.allocate((long) right.length * Float.BYTES);
                MemorySegment actual = arena.allocate((long) (m * n) * Float.BYTES);
                write(a, left);
                write(b, right);

                MatmulCpu.matmul(a, b, actual, m, n, k);

                for (int i = 0; i < expected.length; i++) {
                    float value = actual.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                    assertClose(expected[i], value, 2.0e-5f, 2.0e-5f,
                            "matmul shape=[" + m + "," + n + "," + k + "] index=" + i);
                }
            }
        }
    }

    private static void assertPointwise(
            int length,
            float[] left,
            float[] right,
            MemorySegment output,
            PointwiseKernel kernel,
            ScalarOperation oracle,
            String operation) {
        // Re-create input segments for each call so the kernel is tested only
        // against the exact arrays used by the scalar oracle.
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment a = arena.allocate((long) length * Float.BYTES);
            MemorySegment b = arena.allocate((long) length * Float.BYTES);
            write(a, left);
            write(b, right);
            kernel.apply(a, b, output, length);
            for (int i = 0; i < length; i++) {
                float expected = oracle.apply(left[i], right[i]);
                float actual = output.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                assertClose(expected, actual, ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE,
                        operation + " length=" + length + " index=" + i);
            }
        }
    }

    private static float[] randomMatrix(Random random, int length) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) {
            values[i] = (random.nextFloat() - 0.5f) * 2.0f;
        }
        return values;
    }

    private static float[] scalarMatmul(float[] a, float[] b, int m, int n, int k) {
        float[] result = new float[m * n];
        for (int row = 0; row < m; row++) {
            for (int column = 0; column < n; column++) {
                double sum = 0.0;
                for (int inner = 0; inner < k; inner++) {
                    sum += (double) a[row * k + inner] * b[inner * n + column];
                }
                result[row * n + column] = (float) sum;
            }
        }
        return result;
    }

    private static void write(MemorySegment target, float[] values) {
        for (int i = 0; i < values.length; i++) {
            target.setAtIndex(ValueLayout.JAVA_FLOAT, i, values[i]);
        }
    }

    private static void assertClose(float expected, float actual, float absolute, float relative, String context) {
        assertTrue(Float.isFinite(actual), context + ": expected finite result but got " + actual);
        float allowed = Math.max(absolute, relative * Math.max(Math.abs(expected), Math.abs(actual)));
        assertEquals(expected, actual, allowed, context);
    }

    @FunctionalInterface
    private interface PointwiseKernel {
        void apply(MemorySegment left, MemorySegment right, MemorySegment output, long length);
    }

    @FunctionalInterface
    private interface ScalarOperation {
        float apply(float left, float right);
    }
}
