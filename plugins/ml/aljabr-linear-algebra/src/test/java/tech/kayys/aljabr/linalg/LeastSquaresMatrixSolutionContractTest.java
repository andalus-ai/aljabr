package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** Verifies the common result surface without erasing algorithm-specific diagnostics. */
class LeastSquaresMatrixSolutionContractTest {

    @Test
    void qrAndPivotedQrExposeCommonFullRankDiagnostics() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}
        });
        Matrix expected = Matrix.of(new double[][]{{2.0, -1.0}, {0.5, 3.0}});
        Matrix b = a.multiply(expected);

        LeastSquaresMatrixSolution qr =
                QRDecomposition.factor(a).solveLeastSquaresWithDiagnostics(b);
        LeastSquaresMatrixSolution pivoted =
                PivotedQRDecomposition.factor(a).solveLeastSquaresWithDiagnostics(b);

        assertSolutionEquals(expected, qr.solution(), 1.0e-12);
        assertSolutionEquals(expected, pivoted.solution(), 1.0e-12);
        assertEquals(2, qr.rank());
        assertEquals(2, pivoted.rank());
        assertEquals(2, qr.residualNorms().length);
        assertEquals(2, pivoted.residualNorms().length);
        assertTrue(qr.conditionEstimate() >= 1.0);
        assertTrue(pivoted.conditionEstimate() >= 1.0);
    }

    @Test
    void svdUsesSameResultContractButRetainsSpectralConditionSemantics() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}
        });
        Matrix expected = Matrix.of(new double[][]{{2.0, -1.0}, {0.5, 3.0}});
        Matrix b = a.multiply(expected);

        LeastSquaresMatrixSolution result =
                SingularValueDecomposition.factor(a).solveWithDiagnostics(b);

        assertSolutionEquals(expected, result.solution(), 1.0e-10);
        assertEquals(2, result.rank());
        assertEquals(2, result.residualNorms().length);
        assertTrue(result.conditionEstimate() >= 1.0);
        assertTrue(result instanceof SvdLeastSquaresMatrixResult);
    }

    @Test
    void residualNormsArePerRightHandSideAndDefensivelyCopied() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}
        });
        Matrix expected = Matrix.of(new double[][]{{2.0, -1.0}, {0.5, 3.0}});
        Matrix b = a.multiply(expected);

        LeastSquaresMatrixSolution result =
                QRDecomposition.factor(a).solveLeastSquaresWithDiagnostics(b);
        double[] residuals = result.residualNorms();
        residuals[0] = 12345.0;

        assertNotEquals(12345.0, result.residualNorms()[0]);
        assertEquals(2, result.residualNorms().length);
        assertEquals(0.0, result.residualNorms()[0], 1.0e-12);
        assertEquals(0.0, result.residualNorms()[1], 1.0e-12);
    }

    private static void assertSolutionEquals(Matrix expected, Matrix actual, double tolerance) {
        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.columns(), actual.columns());
        for (int row = 0; row < expected.rows(); row++) {
            for (int column = 0; column < expected.columns(); column++) {
                assertEquals(expected.get(row, column), actual.get(row, column), tolerance,
                        "solution entry (" + row + ", " + column + ")");
            }
        }
    }
}
