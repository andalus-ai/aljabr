package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class FrancisDoubleShiftQrStepTest {

    @Test
    void handlesTrailingComplexConjugatePairAndPreservesSimilarity() {
        Matrix input = Matrix.of(new double[][]{
                {4.0, 1.0, -2.0, 2.0},
                {1.0, 2.0, 0.0, 1.0},
                {0.0, 3.0, 1.0, -1.0},
                {0.0, 0.0, 2.0, 1.0}
        });
        assertTrue(RealSchurShift.fromTrailingBlock(input).hasComplexConjugatePair());

        FrancisDoubleShiftQrStep step = FrancisDoubleShiftQrStep.apply(input);

        assertHessenberg(step.hessenberg());
        assertTrue(step.residualNorm(input) < 1.0e-12);
        assertTrue(step.orthogonalityError() < 1.0e-12);
    }

    @Test
    void supportsRepeatedRealExceptionalShiftPolynomial() {
        Matrix input = Matrix.of(new double[][]{
                {4.0, 1.0, -2.0, 2.0},
                {1.0, 2.0, 0.0, 1.0},
                {0.0, 3.0, 1.0, -1.0},
                {0.0, 0.0, 2.0, 1.0}
        });

        FrancisDoubleShiftQrStep step = FrancisDoubleShiftQrStep.apply(input, 1.75);

        assertHessenberg(step.hessenberg());
        assertTrue(step.residualNorm(input) < 1.0e-12);
        assertTrue(step.orthogonalityError() < 1.0e-12);
    }

    @Test
    void rejectsNonFiniteExceptionalShift() {
        Matrix input = Matrix.of(new double[][]{
                {1.0, 2.0, 0.0},
                {1.0, 1.0, 2.0},
                {0.0, 1.0, 1.0}
        });
        assertThrows(IllegalArgumentException.class,
                () -> FrancisDoubleShiftQrStep.apply(input, Double.NaN));
    }

    @Test
    void handlesThreeByThreeAndTwoByTwoMatrices() {
        Matrix three = Matrix.of(new double[][]{
                {2.0, 1.0, 0.5},
                {1.0, 0.0, -2.0},
                {0.0, 2.0, 0.0}
        });
        FrancisDoubleShiftQrStep threeStep = FrancisDoubleShiftQrStep.apply(three);
        assertHessenberg(threeStep.hessenberg());
        assertTrue(threeStep.residualNorm(three) < 1.0e-12);
        assertTrue(threeStep.orthogonalityError() < 1.0e-12);

        Matrix two = Matrix.of(new double[][]{{1.0, -2.0}, {2.0, 1.0}});
        FrancisDoubleShiftQrStep twoStep = FrancisDoubleShiftQrStep.apply(two);
        assertSame(two, twoStep.hessenberg());
        assertEquals(0.0, twoStep.orthogonalityError());
    }

    @Test
    void supportsLargeFiniteEntriesThroughNormalization() {
        Matrix input = Matrix.of(new double[][]{
                {1.0e200, 2.0e200, -1.0e200},
                {1.0e200, -1.0e200, 3.0e200},
                {0.0, 1.0e200, 2.0e200}
        });

        FrancisDoubleShiftQrStep step = FrancisDoubleShiftQrStep.apply(input);

        assertHessenberg(step.hessenberg());
        assertTrue(step.orthogonalityError() < 1.0e-12);
    }

    @Test
    void leavesZeroMatrixUnchanged() {
        Matrix zero = Matrix.of(new double[][]{
                {0.0, 0.0, 0.0},
                {0.0, 0.0, 0.0},
                {0.0, 0.0, 0.0}
        });
        FrancisDoubleShiftQrStep step = FrancisDoubleShiftQrStep.apply(zero);
        assertSame(zero, step.hessenberg());
        assertEquals(0.0, step.orthogonalityError());
    }

    @Test
    void rejectsNonSquareAndNonHessenbergInputs() {
        assertThrows(IllegalArgumentException.class, () ->
                FrancisDoubleShiftQrStep.apply(Matrix.of(new double[][]{{1.0, 2.0}})));
        assertThrows(IllegalArgumentException.class, () ->
                FrancisDoubleShiftQrStep.apply(Matrix.of(new double[][]{
                        {1.0, 0.0, 0.0},
                        {0.0, 1.0, 0.0},
                        {1.0, 0.0, 1.0}
                })));
    }

    private static void assertHessenberg(Matrix matrix) {
        for (int row = 2; row < matrix.rows(); row++) {
            for (int column = 0; column < row - 1; column++) {
                assertEquals(0.0, matrix.get(row, column));
            }
        }
    }
}
