package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Common vector-result contract across QR, pivoted QR, and SVD. */
class LeastSquaresVectorSolutionContractTest {

    @Test
    void qrAndPivotedQrExposeCommonFullRankDiagnostics() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}
        });
        Vector expected = Vector.of(2.0, -0.5);
        Vector b = a.multiply(expected);

        LeastSquaresVectorSolution qr =
                QRDecomposition.factor(a).solveLeastSquaresWithDiagnostics(b);
        LeastSquaresVectorSolution pivoted =
                PivotedQRDecomposition.factor(a).solveLeastSquaresWithDiagnostics(b);

        assertVectorEquals(expected, qr.solution(), 1.0e-12);
        assertVectorEquals(expected, pivoted.solution(), 1.0e-12);
        assertEquals(2, qr.rank());
        assertEquals(2, pivoted.rank());
        assertEquals(0.0, qr.residualNorm(), 1.0e-12);
        assertEquals(0.0, pivoted.residualNorm(), 1.0e-12);
        assertTrue(qr.conditionEstimate() >= 1.0);
        assertTrue(pivoted.conditionEstimate() >= 1.0);
    }

    @Test
    void svdSharesContractAndReportsMinimumNormForRankDeficientSystem() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}
        });
        Vector b = Vector.of(1.0, 2.0, 3.0);

        LeastSquaresVectorSolution result =
                SingularValueDecomposition.factor(a).solveWithDiagnostics(b);

        assertTrue(result instanceof SvdLeastSquaresResult);
        assertEquals(1, result.rank());
        assertEquals(0.2, result.solution().get(0), 1.0e-9);
        assertEquals(0.4, result.solution().get(1), 1.0e-9);
        assertEquals(0.0, result.residualNorm(), 1.0e-9);
        assertTrue(result.conditionEstimate() >= 1.0);
    }

    @Test
    void reportedResidualMatchesDirectResidualNorm() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}
        });
        Vector b = Vector.of(2.0, 2.0, 4.0, 5.0);

        LeastSquaresVectorSolution qr =
                QRDecomposition.factor(a).solveLeastSquaresWithDiagnostics(b);
        LeastSquaresVectorSolution svd =
                SingularValueDecomposition.factor(a).solveWithDiagnostics(b);

        double directQr = a.multiply(qr.solution()).subtract(b).norm2();
        double directSvd = a.multiply(svd.solution()).subtract(b).norm2();
        assertEquals(directQr, qr.residualNorm(), 1.0e-12);
        assertEquals(directSvd, svd.residualNorm(), 1.0e-12);
    }

    @Test
    void factorizationRankDiagnosticsShareShapeWithoutErasingThresholdSemantics() {
        Matrix fullRank = Matrix.of(new double[][]{
                {1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}
        });
        Matrix rankDeficient = Matrix.of(new double[][]{
                {1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}
        });

        NumericalRankDiagnostics qr = QRDecomposition.factor(fullRank).rankDiagnostics();
        NumericalRankDiagnostics pivoted = PivotedQRDecomposition.factor(rankDeficient).rankDiagnostics();
        NumericalRankDiagnostics svd = SingularValueDecomposition.factor(rankDeficient).rankDiagnostics();

        assertEquals(2, qr.rank());
        assertEquals(2, qr.dimension());
        assertEquals(0, qr.nullity());
        assertTrue(qr.isFullColumnRank());

        assertEquals(1, pivoted.rank());
        assertEquals(2, pivoted.dimension());
        assertEquals(1, pivoted.nullity());
        assertFalse(pivoted.isFullColumnRank());

        assertEquals(1, svd.rank());
        assertEquals(2, svd.dimension());
        assertEquals(1, svd.nullity());
        assertFalse(svd.isFullColumnRank());

        assertEquals(PivotedQRDecomposition.factor(rankDeficient).rankThreshold(),
                pivoted.rankThreshold());
        assertEquals(SingularValueDecomposition.factor(rankDeficient).rankThreshold(),
                svd.rankThreshold());
        assertTrue(qr.rankThreshold() >= 0.0);
        assertTrue(pivoted.rankThreshold() >= 0.0);
        assertTrue(svd.rankThreshold() >= 0.0);
    }

    private static void assertVectorEquals(Vector expected, Vector actual, double tolerance) {
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++)
            assertEquals(expected.get(i), actual.get(i), tolerance, "vector element " + i);
    }
}
