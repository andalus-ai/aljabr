package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.numerics.Tolerance;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Cross-factorization examples that pin down the intended selection contract:
 * QR and pivoted QR solve full-column-rank systems, while SVD also handles
 * rank-deficient and underdetermined systems with minimum-norm solutions.
 */
class FactorizationSelectionContractTest {

    @Test
    void fullRankLeastSquaresSolutionsAgreeAcrossQrPivotedQrAndSvd() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0},
                {1.0, 1.0},
                {1.0, 2.0},
                {1.0, 3.0}
        });
        Vector expected = Vector.of(2.0, -0.5);
        Vector b = a.multiply(expected);

        Vector qr = QRDecomposition.factor(a).solveLeastSquares(b);
        PivotedQRDecomposition pivoted = PivotedQRDecomposition.factor(a);
        Vector cpqr = pivoted.solveLeastSquares(b);
        Vector svd = SingularValueDecomposition.factor(a).solve(b);

        assertEquals(2, pivoted.rank());
        assertTrue(pivoted.isFullColumnRank());
        assertVectorClose(expected, qr, 1.0e-10);
        assertVectorClose(expected, cpqr, 1.0e-10);
        assertVectorClose(expected, svd, 1.0e-10);
        assertVectorClose(qr, cpqr, 1.0e-10);
        assertVectorClose(qr, svd, 1.0e-10);
    }

    @Test
    void rankDeficientSystemRequiresSvdForMinimumNormSolution() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 2.0},
                {2.0, 4.0},
                {3.0, 6.0}
        });
        Vector b = Vector.of(1.0, 2.0, 3.0);
        Tolerance tolerance = Tolerance.relativeOnly(1.0e-12);

        assertThrows(SingularMatrixException.class,
                () -> QRDecomposition.factor(a, tolerance));
        PivotedQRDecomposition pivoted = PivotedQRDecomposition.factor(a, tolerance);
        assertEquals(1, pivoted.rank());
        assertFalse(pivoted.isFullColumnRank());
        assertEquals(1, pivoted.nullity());
        assertThrows(SingularMatrixException.class,
                () -> pivoted.solveLeastSquares(b));

        Vector minimumNorm = SingularValueDecomposition.factor(a, tolerance).solve(b);
        assertEquals(0.2, minimumNorm.get(0), 1.0e-9);
        assertEquals(0.4, minimumNorm.get(1), 1.0e-9);
        assertVectorClose(b, a.multiply(minimumNorm), 1.0e-9);
    }

    @Test
    void wideSystemUsesSvdToReturnMinimumNormSolution() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0, 1.0},
                {0.0, 1.0, 1.0}
        });
        Vector b = Vector.of(2.0, 3.0);

        assertThrows(IllegalArgumentException.class, () -> QRDecomposition.factor(a));
        assertThrows(IllegalArgumentException.class, () -> PivotedQRDecomposition.factor(a));

        Vector solution = SingularValueDecomposition.factor(a).solve(b);

        assertEquals(1.0 / 3.0, solution.get(0), 1.0e-9);
        assertEquals(4.0 / 3.0, solution.get(1), 1.0e-9);
        assertEquals(5.0 / 3.0, solution.get(2), 1.0e-9);
        assertVectorClose(b, a.multiply(solution), 1.0e-9);
    }

    private static void assertVectorClose(Vector expected, Vector actual, double tolerance) {
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++) {
            assertEquals(expected.get(i), actual.get(i), tolerance, "vector element " + i);
        }
    }
}
