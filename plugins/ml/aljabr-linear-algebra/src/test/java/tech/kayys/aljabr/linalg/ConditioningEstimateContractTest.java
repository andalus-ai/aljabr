package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ConditioningEstimateContractTest {

    @Test
    void qrDiagnosticsIdentifyTriangularDiagonalSpread() {
        Matrix a = Matrix.of(new double[][]{{1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}});
        ConditioningEstimate estimate = QRDecomposition.factor(a).conditioning();
        assertEquals(ConditioningEstimate.Kind.TRIANGULAR_DIAGONAL_SPREAD, estimate.kind());
        assertTrue(estimate.value() >= 1.0);
    }

    @Test
    void pivotedQrDiagnosticsIdentifyTriangularDiagonalSpread() {
        Matrix a = Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}});
        ConditioningEstimate estimate = PivotedQRDecomposition.factor(a).conditioning();
        assertEquals(ConditioningEstimate.Kind.TRIANGULAR_DIAGONAL_SPREAD, estimate.kind());
        assertTrue(estimate.value() >= 1.0);
    }

    @Test
    void svdDiagnosticsIdentifyRetainedSingularSpectrum() {
        Matrix a = Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}});
        ConditioningEstimate estimate = SingularValueDecomposition.factor(a).conditioning();
        assertEquals(ConditioningEstimate.Kind.RETAINED_SINGULAR_SPECTRUM, estimate.kind());
        assertEquals(1.0, estimate.value(), 1.0e-9);
    }

    @Test
    void leastSquaresResultsExposeTheirConditioningSemantics() {
        Matrix a = Matrix.of(new double[][]{{1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}});
        Vector b = Vector.of(1.0, 2.0, 3.0);
        LeastSquaresVectorSolution qr = QRDecomposition.factor(a).solveLeastSquaresWithDiagnostics(b);
        LeastSquaresVectorSolution svd = SingularValueDecomposition.factor(a).solveWithDiagnostics(b);

        assertEquals(ConditioningEstimate.Kind.TRIANGULAR_DIAGONAL_SPREAD, qr.conditioning().kind());
        assertEquals(ConditioningEstimate.Kind.RETAINED_SINGULAR_SPECTRUM, svd.conditioning().kind());
        assertEquals(qr.conditionEstimate(), qr.conditioning().value());
        assertEquals(svd.conditionEstimate(), svd.conditioning().value());
    }
}
