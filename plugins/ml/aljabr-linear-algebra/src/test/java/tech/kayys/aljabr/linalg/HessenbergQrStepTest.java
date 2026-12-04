package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class HessenbergQrStepTest {

    @Test
    void performsSingleShiftSimilarityAndPreservesHessenbergStructure() {
        Matrix input = Matrix.of(new double[][]{
                {4.0, 1.0, -2.0, 2.0},
                {1.0, 2.0, 0.0, 1.0},
                {0.0, 3.0, 1.0, -1.0},
                {0.0, 0.0, 2.0, 3.0}
        });

        HessenbergQrStep step = HessenbergQrStep.singleShift(input, 2.5);

        assertHessenberg(step.hessenberg());
        assertTrue(step.residualNorm(input) < 1.0e-12);
        assertTrue(step.orthogonalityError() < 1.0e-12);
    }

    @Test
    void handlesTwoByTwoAndOneByOneMatrices() {
        Matrix two = Matrix.of(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        HessenbergQrStep twoStep = HessenbergQrStep.singleShift(two, 0.5);
        assertTrue(twoStep.residualNorm(two) < 1.0e-12);
        assertTrue(twoStep.orthogonalityError() < 1.0e-12);

        Matrix one = Matrix.of(new double[][]{{7.0}});
        HessenbergQrStep oneStep = HessenbergQrStep.singleShift(one, 3.0);
        assertSame(one, oneStep.hessenberg());
        assertEquals(0.0, oneStep.orthogonalityError());
    }

    @Test
    void handlesZeroInitialGivensVector() {
        Matrix input = Matrix.of(new double[][]{
                {2.0, 1.0, 0.0},
                {0.0, 3.0, 4.0},
                {0.0, 5.0, 6.0}
        });

        HessenbergQrStep step = HessenbergQrStep.singleShift(input, 2.0);

        assertHessenberg(step.hessenberg());
        assertTrue(step.residualNorm(input) < 1.0e-12);
        assertTrue(step.orthogonalityError() < 1.0e-12);
    }

    @Test
    void supportsLargeFiniteEntriesWhenRotationsRemainRepresentable() {
        Matrix input = Matrix.of(new double[][]{
                {1.0e200, 2.0e200, 0.0},
                {1.0e200, -1.0e200, 3.0e200},
                {0.0, 1.0e200, 2.0e200}
        });

        HessenbergQrStep step = HessenbergQrStep.singleShift(input, 0.5e200);

        assertHessenberg(step.hessenberg());
        assertTrue(step.orthogonalityError() < 1.0e-12);
    }

    @Test
    void scalesInitialShiftDifferenceBeforeSubtractingLargeOppositeSigns() {
        Matrix input = Matrix.of(new double[][]{
                {Double.MAX_VALUE, 0.0},
                {0.0, -Double.MAX_VALUE}
        });

        HessenbergQrStep step = HessenbergQrStep.singleShift(input, -Double.MAX_VALUE);

        assertTrue(step.orthogonalityError() < 1.0e-12);
        assertEquals(Double.MAX_VALUE, step.hessenberg().get(0, 0));
        assertEquals(-Double.MAX_VALUE, step.hessenberg().get(1, 1));
    }

    @Test
    void rejectsInvalidShapeShiftAndNonHessenbergInput() {
        assertThrows(IllegalArgumentException.class, () ->
                HessenbergQrStep.singleShift(Matrix.of(new double[][]{{1.0, 2.0}}), 0.0));
        assertThrows(IllegalArgumentException.class, () ->
                HessenbergQrStep.singleShift(Matrix.identity(2), Double.NaN));
        assertThrows(IllegalArgumentException.class, () ->
                HessenbergQrStep.singleShift(Matrix.of(new double[][]{
                        {1.0, 0.0, 0.0},
                        {0.0, 1.0, 0.0},
                        {1.0, 0.0, 1.0}
                }), 0.0));
    }

    private static void assertHessenberg(Matrix matrix) {
        for (int row = 2; row < matrix.rows(); row++) {
            for (int column = 0; column < row - 1; column++) {
                assertEquals(0.0, matrix.get(row, column));
            }
        }
    }
}
