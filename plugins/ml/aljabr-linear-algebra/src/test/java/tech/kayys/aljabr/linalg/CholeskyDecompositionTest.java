package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.numerics.Tolerance;
import static org.junit.jupiter.api.Assertions.*;

class CholeskyDecompositionTest {
    @Test void factorsAndSolvesPositiveDefiniteMatrix() {
        Matrix a = Matrix.of(new double[][]{{4, 2}, {2, 3}});
        CholeskyDecomposition cholesky = CholeskyDecomposition.factor(a);
        Matrix l = cholesky.lower();
        Matrix reconstructed = l.multiply(l.transpose());
        for (int i = 0; i < a.rows(); i++)
            for (int j = 0; j < a.columns(); j++)
                assertEquals(a.get(i, j), reconstructed.get(i, j), 1e-12);
        Vector x = cholesky.solve(Vector.of(6, 5));
        assertEquals(1.0, x.get(0), 1e-12);
        assertEquals(1.0, x.get(1), 1e-12);
        assertEquals(8.0, cholesky.determinant(), 1e-12);
        assertEquals(Math.log(8.0), cholesky.logDeterminant(), 1e-12);
    }

    @Test
    void symmetryToleranceIsAppliedToEachMirroredPair() {
        Matrix asymmetric = Matrix.of(new double[][]{
                {1.0e308, 1.0},
                {1.0 + 1.0e-8, 1.0e308}
        });
        Tolerance tolerance = new Tolerance(0.0, 1.0e-12);

        assertThrows(IllegalArgumentException.class,
                () -> CholeskyDecomposition.factor(asymmetric, tolerance));
    }

    @Test
    void acceptsMirroredPairsWithinConfiguredTolerance() {
        Matrix nearlySymmetric = Matrix.of(new double[][]{
                {4.0, 2.0},
                {2.0 + 1.0e-13, 3.0}
        });

        assertDoesNotThrow(() -> CholeskyDecomposition.factor(
                nearlySymmetric, new Tolerance(0.0, 1.0e-12)));
    }

    @Test void rejectsNonsymmetricAndNonPositiveDefiniteMatrices() {
        assertThrows(IllegalArgumentException.class,
                () -> CholeskyDecomposition.factor(Matrix.of(new double[][]{{1, 2}, {0, 1}})));
        assertThrows(SingularMatrixException.class,
                () -> CholeskyDecomposition.factor(Matrix.of(new double[][]{{1, 2}, {2, 1}})));
    }
    @Test void solvesMultipleRightHandSidesWithOneFactorization() {
        Matrix a = Matrix.of(new double[][]{{4.0, 2.0}, {2.0, 3.0}});
        Matrix expected = Matrix.of(new double[][]{{1.0, -2.0}, {1.0, 3.0}});
        Matrix rightHandSides = a.multiply(expected);

        Matrix actual = CholeskyDecomposition.factor(a).solve(rightHandSides);
        for (int row = 0; row < expected.rows(); row++)
            for (int column = 0; column < expected.columns(); column++)
                assertEquals(expected.get(row, column), actual.get(row, column), 1e-12);
        assertEquals(rightHandSides.rows(), actual.rows());
        assertEquals(rightHandSides.columns(), actual.columns());
    }

    @Test void rejectsMultipleRightHandSidesWithWrongRowCount() {
        CholeskyDecomposition decomposition = CholeskyDecomposition.factor(
                Matrix.of(new double[][]{{2.0, 0.0}, {0.0, 3.0}}));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solve(Matrix.of(new double[][]{{1.0, 2.0, 3.0}})));
    }

    @Test void factorsWellConditionedSmallScalePositiveDefiniteMatrix() {
        Matrix a = Matrix.of(new double[][]{{4e-30, 2e-30}, {2e-30, 3e-30}});
        CholeskyDecomposition decomposition = CholeskyDecomposition.factor(a);
        Matrix reconstructed = decomposition.lower().multiply(decomposition.lower().transpose());
        for (int row = 0; row < a.rows(); row++)
            for (int column = 0; column < a.columns(); column++)
                assertEquals(a.get(row, column), reconstructed.get(row, column), 1e-44);
    }

    @Test void seededPositiveDefiniteMatricesReconstructAndSolve() {
        java.util.Random random = new java.util.Random(0x43484f4cL);
        int size = 5;
        double[][] values = new double[size][size];
        for (int row = 0; row < size; row++)
            for (int column = 0; column < size; column++)
                values[row][column] = random.nextDouble() - 0.5;
        Matrix b = Matrix.of(values);
        Matrix a = b.transpose().multiply(b).add(Matrix.identity(size).scale(0.5));
        CholeskyDecomposition decomposition = CholeskyDecomposition.factor(a);
        Matrix reconstructed = decomposition.lower().multiply(decomposition.lower().transpose());
        for (int row = 0; row < size; row++)
            for (int column = 0; column < size; column++)
                assertEquals(a.get(row, column), reconstructed.get(row, column), 1e-10);
        Vector expected = Vector.of(0.25, -0.5, 0.75, -1.0, 0.125);
        Vector rightHandSide = a.multiply(expected);
        assertTrue(a.multiply(decomposition.solve(rightHandSide)).subtract(rightHandSide).norm2() < 1e-10);
    }

    @Test void acceptsPositiveDefiniteMatrixWithSmallPositivePivot() {
        Matrix a = Matrix.of(new double[][]{{1.0, 0.0}, {0.0, 1e-12}});
        CholeskyDecomposition decomposition = CholeskyDecomposition.factor(a);
        Matrix reconstructed = decomposition.lower().multiply(decomposition.lower().transpose());
        assertEquals(1.0, reconstructed.get(0, 0), 1e-15);
        assertEquals(1e-12, reconstructed.get(1, 1), 1e-27);

        Vector solution = decomposition.solve(Vector.of(1.0, 1e-12));
        assertEquals(1.0, solution.get(0), 1e-12);
        assertEquals(1.0, solution.get(1), 1e-12);
    }

    @Test void rejectsAsymmetryWhenUnscaledRowSumWouldOverflow() {
        Matrix a = Matrix.of(new double[][]{{1.0e308, 9.0e307}, {9.0e307 + 1.0e299, 1.0e308}});
        assertThrows(IllegalArgumentException.class, () -> CholeskyDecomposition.factor(a));
    }

    @Test void rejectsZeroAndNegativeCholeskyPivots() {
        assertThrows(SingularMatrixException.class,
                () -> CholeskyDecomposition.factor(Matrix.of(new double[][]{{1.0, 0.0}, {0.0, 0.0}})));
        assertThrows(SingularMatrixException.class,
                () -> CholeskyDecomposition.factor(Matrix.of(new double[][]{{1.0, 0.0}, {0.0, -1e-12}})));
    }
    @Test void logDeterminantRemainsFiniteWhenDeterminantOverflowsOrUnderflows() {
        CholeskyDecomposition large = CholeskyDecomposition.factor(
                Matrix.of(new double[][]{{1.0e200, 0.0}, {0.0, 1.0e200}}));
        assertEquals(2.0 * Math.log(1.0e200), large.logDeterminant(), 1e-12);
        assertEquals(Double.POSITIVE_INFINITY, large.determinant());

        CholeskyDecomposition small = CholeskyDecomposition.factor(
                Matrix.of(new double[][]{{1.0e-200, 0.0}, {0.0, 1.0e-200}}));
        assertEquals(2.0 * Math.log(1.0e-200), small.logDeterminant(), 1e-12);
        assertEquals(0.0, small.determinant());
    }

    @Test void factorsAndSolvesAcrossExtremeDiagonalDynamicRange() {
        Matrix a = Matrix.of(new double[][]{
                {1.0e300, 0.0},
                {0.0, 1.0e-300}
        });
        CholeskyDecomposition decomposition = CholeskyDecomposition.factor(a);

        Matrix expected = Matrix.of(new double[][]{
                {2.0, -3.0},
                {4.0, -5.0}
        });
        Matrix rightHandSides = a.multiply(expected);
        Matrix actual = decomposition.solve(rightHandSides);

        for (int row = 0; row < expected.rows(); row++) {
            for (int column = 0; column < expected.columns(); column++) {
                assertEquals(expected.get(row, column), actual.get(row, column), 1e-12);
            }
        }

        assertEquals(0.0, decomposition.logDeterminant(), 1e-12);
        assertTrue(Double.isFinite(decomposition.lower().get(0, 0)));
        assertTrue(Double.isFinite(decomposition.lower().get(1, 1)));
    }


    @Test void vectorSolveRejectsUnrepresentableResults() {
        CholeskyDecomposition decomposition = CholeskyDecomposition.factor(
                Matrix.of(new double[][]{{1.0e-300}}), new Tolerance(0.0, 0.0));

        assertThrows(ArithmeticException.class,
                () -> decomposition.solve(Vector.of(1.0e308)));
    }

    @Test void matrixSolveRejectsUnrepresentableResults() {
        CholeskyDecomposition decomposition = CholeskyDecomposition.factor(
                Matrix.of(new double[][]{{1.0e-300}}), new Tolerance(0.0, 0.0));

        assertThrows(ArithmeticException.class,
                () -> decomposition.solve(Matrix.of(new double[][]{{1.0e308, -1.0e308}})));
    }

}
