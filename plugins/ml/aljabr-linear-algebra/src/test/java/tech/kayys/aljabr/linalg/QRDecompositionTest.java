package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.numerics.Tolerance;
import static org.junit.jupiter.api.Assertions.*;

class QRDecompositionTest {
    @Test void reconstructsMatrixAndOrthogonalQ() {
        Matrix a = Matrix.of(new double[][]{{12, -51}, {6, 167}, {-4, 24}});
        QRDecomposition qr = QRDecomposition.factor(a);
        Matrix q = qr.q(), r = qr.r();
        Matrix reconstructed = q.multiply(r);
        for (int i = 0; i < a.rows(); i++)
            for (int j = 0; j < a.columns(); j++)
                assertEquals(a.get(i, j), reconstructed.get(i, j), 1e-10);
        assertEquals(a.rows(), q.rows());
        assertEquals(a.columns(), q.columns());
        Matrix identity = q.transpose().multiply(q);
        for (int i = 0; i < identity.rows(); i++)
            for (int j = 0; j < identity.columns(); j++)
                assertEquals(i == j ? 1.0 : 0.0, identity.get(i, j), 1e-10);
    }

    @Test void solvesOverdeterminedLeastSquares() {
        Matrix a = Matrix.of(new double[][]{{1, 1}, {1, 2}, {1, 3}});
        Vector b = Vector.of(1, 2, 2);
        Vector x = QRDecomposition.factor(a).solveLeastSquares(b);
        assertEquals(2.0 / 3.0, x.get(0), 1e-10);
        assertEquals(0.5, x.get(1), 1e-10);
    }

    @Test void rejectsWideAndRankDeficientMatrices() {
        assertThrows(IllegalArgumentException.class,
                () -> QRDecomposition.factor(Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}})));
        assertThrows(SingularMatrixException.class,
                () -> QRDecomposition.factor(Matrix.of(new double[][]{{1, 2}, {2, 4}, {3, 6}})));
    }

    @Test
    void scalesRankThresholdByLargestColumnNormRatherThanRowSum() {
        Matrix matrix = Matrix.of(new double[][]{{1.0, 1.0}, {1.0, -1.0}});
        Tolerance tolerance = Tolerance.relativeOnly(0.9);

        QRDecomposition decomposition = QRDecomposition.factor(matrix, tolerance);

        assertEquals(0.9 * Math.sqrt(2.0), decomposition.rankThreshold(), 1.0e-12);
    }


    @Test
    void rejectsVectorLeastSquaresSolutionThatOverflowsDoublePrecision() {
        Matrix a = Matrix.of(new double[][]{{1.0e-309}});
        Vector b = Vector.of(1.0);

        QRDecomposition decomposition = QRDecomposition.factor(a);

        ArithmeticException error = assertThrows(ArithmeticException.class,
                () -> decomposition.solveLeastSquares(b));
        assertTrue(error.getMessage().contains("row 0"));
    }

    @Test
    void rejectsMatrixLeastSquaresSolutionThatOverflowsDoublePrecision() {
        Matrix a = Matrix.of(new double[][]{{1.0e-309}});
        Matrix b = Matrix.of(new double[][]{{1.0, 2.0}});

        QRDecomposition decomposition = QRDecomposition.factor(a);

        ArithmeticException error = assertThrows(ArithmeticException.class,
                () -> decomposition.solveLeastSquares(b));
        assertTrue(error.getMessage().contains("row 0"));
        assertTrue(error.getMessage().contains("right-hand-side column 0"));
    }

    @Test
    void preservesFiniteLeastSquaresSolutionNearDoublePrecisionLimit() {
        Matrix a = Matrix.of(new double[][]{{1.0e-308}});
        Vector b = Vector.of(1.0);

        Vector solution = QRDecomposition.factor(a).solveLeastSquares(b);

        assertTrue(Double.isFinite(solution.get(0)));
        assertEquals(1.0e308, solution.get(0), 1.0e294);
    }


    @Test void solvesWellConditionedSmallScaleLeastSquaresWithDefaultTolerance() {
        Matrix a = Matrix.of(new double[][]{{1e-15, 1e-15}, {1e-15, 2e-15}, {1e-15, 3e-15}});
        Vector b = Vector.of(1e-15, 2e-15, 2e-15);
        Vector x = QRDecomposition.factor(a).solveLeastSquares(b);
        assertEquals(2.0 / 3.0, x.get(0), 1e-10);
        assertEquals(0.5, x.get(1), 1e-10);
    }

    @Test void solvesMultipleRightHandSidesWithoutMaterializingQ() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 1.0},
                {1.0, 2.0},
                {1.0, 3.0},
                {1.0, 4.0}
        });
        Matrix expected = Matrix.of(new double[][]{
                {2.0, -1.0, 0.5},
                {0.5, 3.0, -2.0}
        });
        Matrix rightHandSides = a.multiply(expected);

        Matrix actual = QRDecomposition.factor(a).solveLeastSquares(rightHandSides);

        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.columns(), actual.columns());
        for (int row = 0; row < expected.rows(); row++)
            for (int column = 0; column < expected.columns(); column++)
                assertEquals(expected.get(row, column), actual.get(row, column), 1.0e-12);
    }

    @Test void rejectsMultipleLeastSquaresRightHandSidesWithWrongRowCount() {
        QRDecomposition decomposition = QRDecomposition.factor(
                Matrix.of(new double[][]{{1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}}));

        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveLeastSquares(Matrix.of(new double[][]{{1.0, 2.0}})));
    }

    @Test void reconstructsExtremeMagnitudeMatrixWithoutHouseholderOverflow() {
        Matrix a = Matrix.of(new double[][]{
                {1.0e308, 0.0},
                {1.0e308, 1.0e308},
                {0.0, 1.0e308}
        });

        QRDecomposition decomposition = QRDecomposition.factor(a);
        Matrix q = decomposition.q();
        Matrix r = decomposition.r();
        Matrix reconstructed = q.multiply(r);
        Matrix orthogonality = q.transpose().multiply(q);

        for (int row = 0; row < a.rows(); row++) {
            for (int column = 0; column < a.columns(); column++) {
                double relativeError = Math.abs(reconstructed.get(row, column) / 1.0e308
                        - a.get(row, column) / 1.0e308);
                assertTrue(relativeError < 1.0e-14,
                        "scaled reconstruction error at (" + row + ", " + column + ")");
            }
        }
        for (int row = 0; row < orthogonality.rows(); row++)
            for (int column = 0; column < orthogonality.columns(); column++)
                assertEquals(row == column ? 1.0 : 0.0,
                        orthogonality.get(row, column), 1.0e-12);
    }

    @Test void seededOverdeterminedSystemsRecoverKnownSolution() {
        java.util.Random random = new java.util.Random(0x51524cL);
        int rows = 9, columns = 4;
        double[][] values = new double[rows][columns];
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
                values[row][column] = random.nextDouble() - 0.5;
        Matrix a = Matrix.of(values);
        double[] expected = new double[columns];
        for (int i = 0; i < columns; i++) expected[i] = random.nextDouble() - 0.5;
        Vector expectedVector = Vector.of(expected);
        Vector b = a.multiply(expectedVector);
        Vector actual = QRDecomposition.factor(a).solveLeastSquares(b);
        assertTrue(a.multiply(actual).subtract(b).norm2() < 1e-10,
                "QR least-squares residual should remain small");
        assertTrue(actual.subtract(expectedVector).norm2() < 1e-10,
                "full-rank QR should recover the generating solution");
    }


    @Test void compactQOperatorsMatchMaterializedThinQ() {
        Matrix a = Matrix.of(new double[][]{
                {12, -51, 4},
                {6, 167, -68},
                {-4, 24, -41},
                {1, 2, 3},
                {5, -2, 1}
        });
        QRDecomposition decomposition = QRDecomposition.factor(a);
        Matrix q = decomposition.q();
        Vector x = Vector.of(0.25, -2.0, 3.5);
        Vector y = Vector.of(1.0, -2.0, 0.5, 4.0, -1.5);

        assertVectorClose(q.multiply(x), decomposition.applyQ(x), 1.0e-12);
        assertVectorClose(q.transpose().multiply(y), decomposition.applyQTranspose(y), 1.0e-12);
        assertVectorClose(x, decomposition.applyQTranspose(decomposition.applyQ(x)), 1.0e-12);
    }

    @Test void compactQOperatorsValidateDimensions() {
        QRDecomposition decomposition = QRDecomposition.factor(
                Matrix.of(new double[][]{{2, 1}, {1, 3}, {4, -1}}));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.applyQ(Vector.of(1, 2, 3)));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.applyQTranspose(Vector.of(1, 2)));
    }

    @Test
    void exposesRankThresholdAndDiagonalConditionIndicator() {
        Matrix matrix = Matrix.of(new double[][]{
                {3.0, 0.0},
                {0.0, 2.0},
                {0.0, 0.0}
        });
        Tolerance tolerance = Tolerance.relativeOnly(1.0e-10);

        QRDecomposition decomposition = QRDecomposition.factor(matrix, tolerance);
        SingularValueDecomposition svd = SingularValueDecomposition.factor(matrix, tolerance);

        assertEquals(3.0e-10, decomposition.rankThreshold(), 1.0e-24);
        assertEquals(1.5, decomposition.diagonalConditionEstimate(), 1.0e-12);
        assertEquals(svd.conditionNumber(), decomposition.diagonalConditionEstimate(), 1.0e-12);
    }

    @Test
    void exposesIndividualDiagonalMagnitudesForConditioningDiagnostics() {
        Matrix matrix = Matrix.of(new double[][]{
                {8.0, 0.0},
                {0.0, 2.0},
                {0.0, 0.0}
        });

        QRDecomposition decomposition = QRDecomposition.factor(matrix);

        assertEquals(8.0, decomposition.largestDiagonalMagnitude(), 1.0e-12);
        assertEquals(2.0, decomposition.smallestDiagonalMagnitude(), 1.0e-12);
        assertEquals(4.0, decomposition.diagonalConditionEstimate(), 1.0e-12);
    }

    @Test
    void diagonalConditionIndicatorReflectsTriangularDiagonalSpread() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e6, 0.0},
                {0.0, 1.0},
                {0.0, 0.0}
        });

        QRDecomposition decomposition = QRDecomposition.factor(matrix);

        assertEquals(1.0e6, decomposition.diagonalConditionEstimate(), 1.0e-6);
    }

    private static void assertVectorClose(Vector expected, Vector actual, double tolerance) {
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++)
            assertEquals(expected.get(i), actual.get(i), tolerance, "vector element " + i);
    }

}
