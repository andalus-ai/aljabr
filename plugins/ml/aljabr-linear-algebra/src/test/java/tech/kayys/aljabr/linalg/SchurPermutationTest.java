package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class SchurPermutationTest {

    @Test
    void isolatesLeadingColumnsAndTrailingRowsWithOrthogonalSimilarity() {
        Matrix input = Matrix.of(new double[][]{
                {2.0, 0.0, 0.0, 0.0},
                {0.0, 3.0, 4.0, 0.0},
                {0.0, 5.0, 6.0, 0.0},
                {0.0, 0.0, 0.0, 7.0}
        });

        SchurPermutation.Result result = SchurPermutation.isolate(input);

        assertEquals(0, result.low());
        assertEquals(1, result.high());
        assertEquals(0.0, result.matrix().get(2, 1), 0.0);
        assertEquals(0.0, result.matrix().get(3, 2), 0.0);
        assertEquals(0.0, result.matrix().get(2, 0), 0.0);
        assertTrue(result.residualNorm(input) < 1.0e-12);
        assertTrue(orthogonalityError(result.orthogonal()) < 1.0e-15);
    }

    @Test
    void leavesDenseMatrixActiveWithoutChangingItsOrder() {
        Matrix input = Matrix.of(new double[][]{
                {1.0, 2.0, 3.0},
                {4.0, 5.0, 6.0},
                {7.0, 8.0, 9.0}
        });

        SchurPermutation.Result result = SchurPermutation.isolate(input);

        assertEquals(0, result.low());
        assertEquals(2, result.high());
        assertArrayEquals(new int[]{0, 1, 2}, result.permutation());
        assertEquals(0.0, result.residualNorm(input), 0.0);
    }

    @Test
    void handlesFullyDiagonalAndEmptyMatrices() {
        SchurPermutation.Result diagonal = SchurPermutation.isolate(
                Matrix.of(new double[][]{{1.0, 0.0}, {0.0, 2.0}}));
        assertEquals(0, diagonal.low());
        assertEquals(-1, diagonal.high());

        Matrix isolatedColumn = Matrix.of(new double[][]{
                {1.0, 2.0, 0.0},
                {0.0, 3.0, 4.0},
                {0.0, 5.0, 6.0}
        });
        SchurPermutation.Result leading = SchurPermutation.isolate(isolatedColumn);
        assertEquals(1, leading.low());
        assertEquals(2, leading.high());
        assertEquals(0.0, leading.matrix().get(1, 0), 0.0);
        assertEquals(0.0, leading.matrix().get(2, 0), 0.0);
    }

    @Test
    void returnsDefensivePermutationCopies() {
        SchurPermutation.Result result = SchurPermutation.isolate(Matrix.identity(2));
        int[] permutation = result.permutation();
        permutation[0] = 1;
        assertArrayEquals(new int[]{0, 1}, result.permutation());
    }

    @Test
    void rejectsNonsquareAndNonFiniteInputs() {
        assertThrows(IllegalArgumentException.class,
                () -> SchurPermutation.isolate(Matrix.of(new double[][]{{1.0, 2.0}})));
        assertThrows(IllegalArgumentException.class,
                () -> SchurPermutation.isolate(Matrix.of(new double[][]{
                        {1.0, Double.NaN}, {0.0, 2.0}
                })));
    }

    private static double orthogonalityError(Matrix q) {
        double maximum = 0.0;
        for (int row = 0; row < q.rows(); row++) {
            for (int column = 0; column < q.columns(); column++) {
                double dot = 0.0;
                for (int k = 0; k < q.rows(); k++) {
                    dot = Math.fma(q.get(k, row), q.get(k, column), dot);
                }
                maximum = Math.max(maximum,
                        Math.abs(dot - (row == column ? 1.0 : 0.0)));
            }
        }
        return maximum;
    }
}
