package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class HessenbergDecompositionTest {

    @Test
    void reducesDenseMatrixAndReconstructsInput() {
        Matrix input = Matrix.of(new double[][]{
                {4.0, 1.0, -2.0, 2.0},
                {1.0, 2.0, 0.0, 1.0},
                {-2.0, 0.0, 3.0, -2.0},
                {2.0, 1.0, -2.0, -1.0}
        });

        HessenbergDecomposition decomposition = HessenbergDecomposition.factor(input);

        assertHessenberg(decomposition.hessenberg(), 1.0e-14);
        assertTrue(decomposition.residualNorm(input) < 1.0e-10);
        assertTrue(decomposition.orthogonalityError() < 1.0e-12);
    }

    @Test
    void preservesAlreadyHessenbergMatrix() {
        Matrix input = Matrix.of(new double[][]{
                {1.0, 2.0, 3.0},
                {4.0, 5.0, 6.0},
                {0.0, 7.0, 8.0}
        });

        HessenbergDecomposition decomposition = HessenbergDecomposition.factor(input);

        assertMatrixClose(input, decomposition.hessenberg(), 0.0);
        assertMatrixClose(Matrix.identity(3), decomposition.orthogonal(), 0.0);
    }

    @Test
    void handlesOneAndTwoDimensionalMatrices() {
        Matrix one = Matrix.of(new double[][]{{7.0}});
        HessenbergDecomposition oneResult = HessenbergDecomposition.factor(one);
        assertMatrixClose(one, oneResult.hessenberg(), 0.0);
        assertMatrixClose(Matrix.identity(1), oneResult.orthogonal(), 0.0);

        Matrix two = Matrix.of(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        HessenbergDecomposition twoResult = HessenbergDecomposition.factor(two);
        assertMatrixClose(two, twoResult.hessenberg(), 0.0);
        assertMatrixClose(Matrix.identity(2), twoResult.orthogonal(), 0.0);
    }

    @Test
    void seededMatricesRetainHessenbergStructureAndSimilarity() {
        java.util.Random random = new java.util.Random(0x48455353L);
        for (int size = 3; size <= 8; size++) {
            double[][] values = new double[size][size];
            for (int row = 0; row < size; row++)
                for (int column = 0; column < size; column++)
                    values[row][column] = random.nextDouble() - 0.5;

            Matrix input = Matrix.of(values);
            HessenbergDecomposition decomposition = HessenbergDecomposition.factor(input);

            assertHessenberg(decomposition.hessenberg(), 0.0);
            assertTrue(decomposition.residualNorm(input) < 1.0e-9 * size);
            assertTrue(decomposition.orthogonalityError() < 1.0e-12);
        }
    }

    @Test
    void rejectsNonsquareInputAndMismatchedResidualShape() {
        assertThrows(IllegalArgumentException.class,
                () -> HessenbergDecomposition.factor(Matrix.of(new double[][]{{1.0, 2.0, 3.0}})));

        HessenbergDecomposition decomposition =
                HessenbergDecomposition.factor(Matrix.identity(3));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.residualNorm(Matrix.identity(2)));
    }

    @Test
    void handlesLargeFiniteEntriesWhenHouseholderNormIsRepresentable() {
        Matrix input = Matrix.of(new double[][]{
                {1.0, 0.0, 0.0},
                {0.0, 6.0e307, 2.0e307},
                {0.0, 2.0e307, -6.0e307}
        });

        HessenbergDecomposition decomposition = HessenbergDecomposition.factor(input);

        assertHessenberg(decomposition.hessenberg(), 0.0);
        assertTrue(decomposition.orthogonalityError() < 1.0e-12);
        assertTrue(decomposition.residualNorm(input) < 1.0e293);
    }

    private static void assertHessenberg(Matrix matrix, double tolerance) {
        for (int row = 0; row < matrix.rows(); row++)
            for (int column = 0; column < row - 1; column++)
                assertEquals(0.0, matrix.get(row, column), tolerance,
                        "nonzero entry below first subdiagonal at (" + row + ", " + column + ")");
    }

    private static void assertMatrixClose(Matrix expected, Matrix actual, double tolerance) {
        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.columns(), actual.columns());
        for (int row = 0; row < expected.rows(); row++)
            for (int column = 0; column < expected.columns(); column++)
                assertEquals(expected.get(row, column), actual.get(row, column), tolerance,
                        "mismatch at (" + row + ", " + column + ")");
    }
}
