package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.numerics.Tolerance;

class MatrixFundamentalsTest {

    private static final Matrix SAMPLE = Matrix.of(new double[][]{
            {1.0, -2.0, 3.0},
            {4.0, 5.0, -6.0}
    });

    @Test
    void diagonalFactoriesPlaceEntriesOnTheMainDiagonalOnly() {
        Matrix fromArray = Matrix.diagonal(2.0, -3.0, 5.0);
        Matrix fromVector = Matrix.diagonal(Vector.of(2.0, -3.0, 5.0));

        for (int row = 0; row < 3; row++) {
            for (int column = 0; column < 3; column++) {
                double expected = row == column ? new double[]{2.0, -3.0, 5.0}[row] : 0.0;
                assertEquals(expected, fromArray.get(row, column));
                assertEquals(expected, fromVector.get(row, column));
            }
        }
        assertThrows(IllegalArgumentException.class, () -> Matrix.diagonal(new double[0]));
        assertThrows(IllegalArgumentException.class, () -> Matrix.diagonal(1.0, Double.NaN));
    }

    @Test
    void outerProductHasRankOneShapeAndValues() {
        Matrix outer = Matrix.outer(Vector.of(1.0, 2.0, 3.0), Vector.of(4.0, 5.0));

        assertEquals(3, outer.rows());
        assertEquals(2, outer.columns());
        assertEquals(4.0, outer.get(0, 0));
        assertEquals(5.0, outer.get(0, 1));
        assertEquals(12.0, outer.get(2, 0));
        assertEquals(15.0, outer.get(2, 1));
    }

    @Test
    void rowColumnAndDiagonalReturnIndependentCopies() {
        assertArrayEquals(new double[]{4.0, 5.0, -6.0}, SAMPLE.row(1).toArray());
        assertArrayEquals(new double[]{-2.0, 5.0}, SAMPLE.column(1).toArray());
        assertArrayEquals(new double[]{1.0, 5.0}, SAMPLE.diagonal().toArray());
        assertThrows(IndexOutOfBoundsException.class, () -> SAMPLE.row(2));
        assertThrows(IndexOutOfBoundsException.class, () -> SAMPLE.column(-1));
    }

    @Test
    void submatrixUsesHalfOpenRangesAndRejectsBadRanges() {
        Matrix block = SAMPLE.submatrix(0, 2, 1, 3);

        assertEquals(2, block.rows());
        assertEquals(2, block.columns());
        assertEquals(-2.0, block.get(0, 0));
        assertEquals(3.0, block.get(0, 1));
        assertEquals(5.0, block.get(1, 0));
        assertEquals(-6.0, block.get(1, 1));

        assertThrows(IndexOutOfBoundsException.class, () -> SAMPLE.submatrix(0, 3, 0, 1));
        assertThrows(IndexOutOfBoundsException.class, () -> SAMPLE.submatrix(0, 1, 2, 4));
        assertThrows(IndexOutOfBoundsException.class, () -> SAMPLE.submatrix(-1, 1, 0, 1));
        assertThrows(IllegalArgumentException.class, () -> SAMPLE.submatrix(1, 1, 0, 1));
    }

    @Test
    void traceSumsDiagonalAndRequiresSquareInput() {
        assertEquals(6.0, Matrix.of(new double[][]{{1, 9}, {9, 5}}).trace());
        assertThrows(IllegalArgumentException.class, SAMPLE::trace);
        assertThrows(ArithmeticException.class,
                () -> Matrix.diagonal(Double.MAX_VALUE, Double.MAX_VALUE).trace());
    }

    @Test
    void inducedAndFrobeniusNormsMatchHandComputedValues() {
        // Column sums: 5, 7, 9. Row sums: 6, 15.
        assertEquals(9.0, SAMPLE.norm1());
        assertEquals(15.0, SAMPLE.normInfinity());
        assertEquals(Math.sqrt(1 + 4 + 9 + 16 + 25 + 36), SAMPLE.normFrobenius(), 1.0e-15);
    }

    @Test
    void frobeniusNormDoesNotOverflowOrUnderflowOnExtremeScales() {
        Matrix huge = Matrix.of(new double[][]{{3.0e200, 4.0e200}});
        Matrix tiny = Matrix.of(new double[][]{{3.0e-200, 4.0e-200}});

        assertEquals(5.0e200, huge.normFrobenius(), 5.0e200 * 1.0e-15);
        assertEquals(5.0e-200, tiny.normFrobenius(), 5.0e-200 * 1.0e-15);
    }

    @Test
    void isSymmetricHonoursTheScaleAwareTolerance() {
        Matrix symmetric = Matrix.of(new double[][]{{2, 1}, {1, 3}});
        Matrix nearly = Matrix.of(new double[][]{{2, 1}, {1 + 1.0e-14, 3}});
        Matrix clearly = Matrix.of(new double[][]{{2, 1}, {1.5, 3}});
        Tolerance tolerance = Tolerance.relativeOnly(1.0e-10);

        assertTrue(symmetric.isSymmetric(tolerance));
        assertTrue(nearly.isSymmetric(tolerance));
        assertFalse(nearly.isSymmetric(Tolerance.relativeOnly(0.0)));
        assertFalse(clearly.isSymmetric(tolerance));
        assertFalse(SAMPLE.isSymmetric(tolerance), "rectangular matrices are never symmetric");
    }

    @Test
    void largeDiagonalDoesNotMaskOffDiagonalAsymmetry() {
        Matrix nearlySymmetric = Matrix.of(new double[][]{
                {1.0e9, 1.0},
                {1.001, 1.0e9}
        });
        Tolerance tolerance = new Tolerance(1.0e-12, 1.0e-6);

        assertFalse(nearlySymmetric.isSymmetric(tolerance));
        assertTrue(Matrix.of(new double[][]{
                {1.0e9, 1.0},
                {1.0000005, 1.0e9}
        }).isSymmetric(tolerance));
    }

    @Test
    void powerOfFibonacciMatrixProducesExactFibonacciNumbers() {
        Matrix fibonacci = Matrix.of(new double[][]{{1, 1}, {1, 0}});
        double previous = 0.0;
        double current = 1.0;
        for (int n = 1; n <= 40; n++) {
            Matrix power = fibonacci.power(n);
            assertEquals(current, power.get(0, 1), 0.0, "F(" + n + ")");
            assertEquals(current, power.get(1, 0), 0.0);
            double next = previous + current;
            previous = current;
            current = next;
        }
    }

    @Test
    void powerAgreesWithRepeatedMultiplicationAndHandlesZeroAndOne() {
        Matrix a = Matrix.of(new double[][]{{0.5, -1.0, 2.0}, {1.0, 0.25, 0.0}, {-0.5, 3.0, 1.0}});
        Matrix expected = a.multiply(a).multiply(a).multiply(a).multiply(a);

        Matrix actual = a.power(5);
        for (int row = 0; row < 3; row++)
            for (int column = 0; column < 3; column++)
                assertEquals(expected.get(row, column), actual.get(row, column),
                        1.0e-12 * (1.0 + Math.abs(expected.get(row, column))));

        for (int row = 0; row < 3; row++)
            for (int column = 0; column < 3; column++) {
                assertEquals(row == column ? 1.0 : 0.0, a.power(0).get(row, column));
                assertEquals(a.get(row, column), a.power(1).get(row, column));
            }
    }

    @Test
    void powerRejectsNegativeExponentsNonSquareMatricesAndOverflow() {
        assertThrows(IllegalArgumentException.class, () -> Matrix.identity(2).power(-1));
        assertThrows(IllegalArgumentException.class, () -> SAMPLE.power(2));
        assertThrows(IllegalArgumentException.class, () -> Matrix.diagonal(1.0e200, 2.0).power(2));
    }

    @Test
    void vectorNormsMatchHandComputedValues() {
        Vector v = Vector.of(3.0, -4.0, 0.0, 1.0);

        assertEquals(8.0, v.norm1());
        assertEquals(4.0, v.normInfinity());
        assertEquals(Math.sqrt(26.0), v.norm2(), 1.0e-15);
        assertEquals(0.0, Vector.of(0.0, 0.0).normInfinity());
    }
}
